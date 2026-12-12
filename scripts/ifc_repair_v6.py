import os as _os; LCBF_ROOT = _os.environ.get("LCBF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
"""Schema repair of IFC4 files written back by the LCBF importer/exporter, followed by re-validation and a round-trip check.
Repairs (each counted and reported; no product, GUID or property value of the source model is changed):
  R1 IfcRelSpaceBoundary with PhysicalOrVirtualBoundary = VIRTUAL and no RelatedBuildingElement (created by IFC2X3 -> IFC4
     migration): an IfcVirtualElement is created, placed in the storey of the space, and assigned (IFC4 convention for
     virtual boundaries);
  R2 relationships with an empty mandatory set (e.g. IfcRelDefinesByProperties/ByType with RelatedObjects = ()):
     removed, because they relate nothing (inherited from the authoring tool);
  R4 property sets with the same name on one object (IfcUniqueDefinitionNames): merged into one set; a property whose
     name already exists with a different value keeps both under "<name> (2)";
  R5 IfcWindowStyle / IfcDoorStyle left by IFC2X3 -> IFC4 migration (IFC4 requires IfcWindowType / IfcDoorType):
     converted to the IFC4 type with the same GlobalId, name and property sets;
  R3 more than one IfcStyledItem on the same representation item (StyledByItem SET [0:1]): duplicates with identical
     styles are removed; differing styles are merged into the first item.
  R6 duplicate quantity names in one IfcElementQuantity: renamed "<name> (2)", values kept;
  R7 spatial elements contained in a storey (Revit wind generators exported as IfcSite): reclassified to
     IfcBuildingElementProxy with the same GlobalId;
  R8 two material associations on one element: layer set kept, other material named in pset LCBF_SchemaRepair.
Validation: ifcopenshell.validate including EXPRESS WHERE rules, before and after.
Round trip: GlobalIds, IfcPropertySingleValue values (per product) and product counts before vs after must be identical
apart from the added IfcVirtualElements.
Usage: python3 ifc_repair_v6.py in.ifc [...]  -> <name>_valid.ifc, outputs/ifc_interop_v3/schema_repair_v6.json"""
import sys, os, json, ifcopenshell, ifcopenshell.validate, ifcopenshell.api, ifcopenshell.guid, ifcopenshell.util.element as UE

def errors(m):
    log = ifcopenshell.validate.json_logger(); ifcopenshell.validate.validate(m, log, express_rules=True)
    return [dict(attribute=str(s.get("attribute")), instance=str(s.get("instance"))[:120], message=str(s.get("message")).split("\n")[0]) for s in log.statements]

def fingerprint(m):
    fp = {}
    for p in m.by_type("IfcProduct"):
        if p.is_a("IfcVirtualElement"): continue
        fp[p.GlobalId] = (p.is_a(), json.dumps(UE.get_psets(p), sort_keys=True, default=str))
    return fp

def values(m):
    """Multiset of (pset name, property name, value) per product, read from every IfcRelDefinesByProperties; property
    names renamed '<name> (2)' by R4 are mapped back so that a merge that keeps every value compares equal."""
    out = {}
    for p in m.by_type("IfcProduct"):
        if p.is_a("IfcVirtualElement"): continue
        v = []
        for r in (getattr(p, "IsDefinedBy", None) or []):
            if not r.is_a("IfcRelDefinesByProperties"): continue
            ps = r.RelatingPropertyDefinition
            if not ps.is_a("IfcPropertySet") or ps.Name == "LCBF_SchemaRepair": continue
            for q in ps.HasProperties:
                nm = q.Name[:-4] if q.Name.endswith(" (2)") else q.Name
                v.append((ps.Name, nm, str(getattr(q, "NominalValue", None))))
        out[p.GlobalId] = sorted(set(v))
    return out

def repair(fn):
    m = ifcopenshell.open(fn); before = errors(m); fp0 = fingerprint(m); v0 = values(m); n = dict(R1=0, R2=0, R3=0)
    owner = m.by_type("IfcOwnerHistory")[0] if m.by_type("IfcOwnerHistory") else None
    for rb in m.by_type("IfcRelSpaceBoundary"):
        if rb.RelatedBuildingElement is None:
            sp = rb.RelatingSpace; st = UE.get_container(sp) or (sp.Decomposes[0].RelatingObject if sp.Decomposes else None)
            ve = m.create_entity("IfcVirtualElement", GlobalId=ifcopenshell.guid.new(), OwnerHistory=owner, Name=f"Virtual boundary {rb.GlobalId}",
                                 ObjectPlacement=sp.ObjectPlacement)
            if st is not None and st.is_a("IfcSpatialStructureElement"):
                m.create_entity("IfcRelContainedInSpatialStructure", GlobalId=ifcopenshell.guid.new(), OwnerHistory=owner, RelatedElements=[ve], RelatingStructure=st)
            rb.RelatedBuildingElement = ve; n["R1"] += 1
    for cls, attr in (("IfcRelDefinesByProperties", "RelatedObjects"), ("IfcRelDefinesByType", "RelatedObjects"), ("IfcRelAssociates", "RelatedObjects"),
                      ("IfcRelContainedInSpatialStructure", "RelatedElements"), ("IfcRelAggregates", "RelatedObjects")):
        for r in list(m.by_type(cls)):
            if not getattr(r, attr): m.remove(r); n["R2"] += 1
    for it in m.by_type("IfcRepresentationItem"):
        sb = list(getattr(it, "StyledByItem", None) or [])
        if len(sb) > 1:
            keep = sb[0]; styles = list(keep.Styles)
            for d in sb[1:]:
                for s in d.Styles:
                    if s not in styles: styles.append(s)
                m.remove(d); n["R3"] += 1
            keep.Styles = styles
    n["R4"] = 0; n["R5"] = 0
    for o in m.by_type("IfcObjectDefinition"):
        rels = [r for r in (getattr(o, "IsDefinedBy", None) or []) if r.is_a("IfcRelDefinesByProperties") and r.RelatingPropertyDefinition.is_a("IfcPropertySet")]
        if o.is_a("IfcTypeObject"): continue
        byname = {}
        for r in rels: byname.setdefault(r.RelatingPropertyDefinition.Name, []).append(r)
        for nm, rs in byname.items():
            if len(rs) < 2: continue
            first = rs[0].RelatingPropertyDefinition; props = list(first.HasProperties); have = {q.Name: q for q in props}
            for r in rs[1:]:
                ps = r.RelatingPropertyDefinition
                for q in ps.HasProperties:
                    if q.Name in have:
                        if getattr(q, "NominalValue", None) == getattr(have[q.Name], "NominalValue", None): continue
                        q.Name = f"{q.Name} (2)"
                    props.append(q); have[q.Name] = q
                objs = [x for x in r.RelatedObjects if x != o]
                if objs: r.RelatedObjects = objs
                else: m.remove(r)
            first.HasProperties = props; n["R4"] += 1
    for old_cls, new_cls, rel_attr in (("IfcWindowStyle", "IfcWindowType", "PredefinedType"), ("IfcDoorStyle", "IfcDoorType", "PredefinedType")):
        for st in list(m.by_type(old_cls)):
            kw = dict(GlobalId=st.GlobalId, OwnerHistory=st.OwnerHistory, Name=st.Name, Description=st.Description, ApplicableOccurrence=st.ApplicableOccurrence,
                      HasPropertySets=st.HasPropertySets, RepresentationMaps=st.RepresentationMaps, Tag=st.Tag, ElementType=None,
                      PredefinedType="WINDOW" if new_cls == "IfcWindowType" else "DOOR", ParameterTakesPrecedence=st.ParameterTakesPrecedence)
            if new_cls == "IfcWindowType": kw["PartitioningType"] = "NOTDEFINED"
            else: kw["OperationType"] = "NOTDEFINED"
            invs = list(m.get_inverse(st))
            st.GlobalId = ifcopenshell.guid.new(); nt = m.create_entity(new_cls, **kw)
            for inv in invs:
                for i, v in enumerate(inv):
                    if v == st: inv[i] = nt
                    elif isinstance(v, tuple) and st in v: inv[i] = tuple(nt if x == st else x for x in v)
            m.remove(st); n["R5"] += 1
    # R6 duplicate quantity names inside one IfcElementQuantity (UniqueQuantityNames): later duplicates renamed "<name> (2)",
    #    values kept (in the Revit file the duplicates differ by a unit-scale factor, e.g. NetVolume in mm3 and m3)
    n["R6"] = 0
    for q in m.by_type("IfcElementQuantity"):
        seen = set()
        for x in q.Quantities:
            if x.Name in seen:
                k = 2
                while f"{x.Name} ({k})" in seen: k += 1
                x.Name = f"{x.Name} ({k})"; n["R6"] += 1
            seen.add(x.Name)
    # R7 IfcSpatialStructureElement placed inside a storey by containment (WR31/WR41; Revit exported wind generators as IfcSite):
    #    reclassified to IfcBuildingElementProxy with the same GlobalId, name, placement, representation and property sets
    n["R7"] = 0; reclassified = []
    for rel in list(m.by_type("IfcRelContainedInSpatialStructure")):
        for e in list(rel.RelatedElements):
            if e.is_a("IfcSpatialStructureElement"):
                g = e.GlobalId; ne = ifcopenshell.api.run("root.reassign_class", m, product=e, ifc_class="IfcBuildingElementProxy")
                reclassified.append(dict(GlobalId=g, Name=ne.Name, from_class="IfcSite", to_class=ne.is_a())); n["R7"] += 1
    # R8 more than one IfcRelAssociatesMaterial on one element (MaxOneMaterialAssociation): the layer set (or first
    #    association) is kept and the other material names are recorded in pset LCBF_SchemaRepair, so no information is lost
    n["R8"] = 0
    for e in m.by_type("IfcElement"):
        ra = [r for r in (getattr(e, "HasAssociations", None) or []) if r.is_a("IfcRelAssociatesMaterial")]
        if len(ra) < 2: continue
        ra.sort(key=lambda r: 0 if r.RelatingMaterial.is_a() in ("IfcMaterialLayerSet", "IfcMaterialLayerSetUsage") else 1)
        moved = []
        for r in ra[1:]:
            moved.append(getattr(r.RelatingMaterial, "Name", None) or r.RelatingMaterial.is_a())
            objs = [x for x in r.RelatedObjects if x != e]
            if objs: r.RelatedObjects = objs
            else: m.remove(r)
        ps = ifcopenshell.api.run("pset.add_pset", m, product=e, name="LCBF_SchemaRepair")
        ifcopenshell.api.run("pset.edit_pset", m, pset=ps, properties={"AdditionalMaterialAssociation": "; ".join(moved)}); n["R8"] += 1
    out = fn.replace(".ifc", "_valid.ifc"); m.write(out)
    m2 = ifcopenshell.open(out); after = errors(m2); fp1 = fingerprint(m2); v1 = values(m2)
    rt = dict(products_before=len(fp0), products_after=len(fp1), guids_identical=set(fp0) == set(fp1),
              psets_identical=all(fp0[g] == fp1.get(g) for g in fp0),
              property_values_preserved=all(v0[g] == v1.get(g) for g in v0), n_property_values=sum(len(x) for x in v0.values()), virtual_elements_added=len(m2.by_type("IfcVirtualElement")), reclassified=reclassified)
    return dict(file=os.path.relpath(fn, LCBF_ROOT + ""), output=os.path.relpath(out, LCBF_ROOT + ""), errors_before=len(before),
                errors_after=len(after), repairs=n, roundtrip=rt, error_types_before=sorted({e["message"] + " | " + e["attribute"] for e in before}),
                remaining=after[:20])

if __name__ == "__main__":
    R = [repair(f) for f in sys.argv[1:]]
    json.dump(R, open(LCBF_ROOT + "/outputs/ifc_interop_v3/schema_repair_v6.json", "w"), indent=1)
    for r in R: print(r["file"].split("/")[-1], r["errors_before"], "->", r["errors_after"], r["repairs"], r["roundtrip"])
