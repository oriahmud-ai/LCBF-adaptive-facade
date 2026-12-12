function out = verify_frame(d)
% Independent 3D direct-stiffness solver for the facade support frame (12-DOF Euler-Bernoulli beam-columns),
% same geometry, supports, loads and member properties as the OpenSeesPy model.
J = jsondecode(fileread(fullfile(d, 'frame.json')));
H = J.H; ns = J.n_storeys; np_ = J.n_posts; s = J.spacing; rps = J.rails_per_storey;
E = J.E; G = J.G; sec = J.section; rail = J.rail; pw = J.wk; qd = J.qd; ecc = J.ecc;
nl = ns * rps + 1; z = (0:nl-1) * H / rps;
nid = @(i, k) i * nl + k + 1;              % 0-based post i, level k -> 1-based node
nn = np_ * nl; X = zeros(nn, 3);
for i = 0:np_-1, for k = 0:nl-1, X(nid(i, k), :) = [i * s, 0, z(k+1)]; end, end
el = []; % [n1 n2 A Iy_os Iz_os J vecxz(3) type]
for i = 0:np_-1, for k = 0:nl-2
    el = [el; nid(i,k) nid(i,k+1) sec.A sec.Iz sec.Iy sec.J 1 0 0 1]; %#ok<AGROW>
end, end
for k = 1:nl-1, for i = 0:np_-2
    el = [el; nid(i,k) nid(i+1,k) rail.A rail.Iy rail.Iz rail.J 0 0 1 2]; %#ok<AGROW>
end, end
ndof = 6 * nn; K = sparse(ndof, ndof); F = zeros(ndof, 1);
Ts = cell(size(el,1),1); kls = cell(size(el,1),1);
for e = 1:size(el,1)
    n1 = el(e,1); n2 = el(e,2); A = el(e,3); Iy = el(e,4); Iz = el(e,5); Jt = el(e,6); v = el(e,7:9);
    dx = X(n2,:) - X(n1,:); L = norm(dx); ex = dx / L; ey = cross(v, ex); ey = ey / norm(ey); ez = cross(ex, ey);
    R = [ex; ey; ez]; T = blkdiag(R, R, R, R);
    k = zeros(12);
    k([1 7],[1 7]) = E*A/L * [1 -1; -1 1];
    k([4 10],[4 10]) = G*Jt/L * [1 -1; -1 1];
    a = E*Iz/L^3; kb = a * [12 6*L -12 6*L; 6*L 4*L^2 -6*L 2*L^2; -12 -6*L 12 -6*L; 6*L 2*L^2 -6*L 4*L^2];
    k([2 6 8 12],[2 6 8 12]) = kb;
    a = E*Iy/L^3; kb = a * [12 -6*L -12 -6*L; -6*L 4*L^2 6*L 2*L^2; -12 6*L 12 6*L; -6*L 2*L^2 6*L 4*L^2];
    k([3 5 9 11],[3 5 9 11]) = kb;
    dof = [6*(n1-1)+(1:6), 6*(n2-1)+(1:6)];
    K(dof, dof) = K(dof, dof) + T' * k * T; Ts{e} = T; kls{e} = k;
end
th = H / rps; fixed = false(ndof, 1);
for i = 0:np_-1
    tw = s; if i == 0 || i == np_-1, tw = s/2; end
    for k = 0:nl-1
        tk = th; if k == 0 || k == nl-1, tk = th/2; end
        n = nid(i,k); Fw = pw * tw * tk; Fg = qd * tw * tk;
        F(6*(n-1) + (1:6)) = F(6*(n-1) + (1:6)) + [0; Fw; -Fg; Fg*ecc; 0; 0];
        if mod(k, rps) == 0
            fixed(6*(n-1) + [1 2 6]) = true; if k == 0, fixed(6*(n-1) + 3) = true; end
        end
    end
end
free = ~fixed; u = zeros(ndof, 1); u(free) = K(free, free) \ F(free);
uy = u(2:6:end); dmax = max(abs(uy)); Mmax = 0;
npost = np_ * (nl - 1);
for e = 1:npost
    n1 = el(e,1); n2 = el(e,2); dof = [6*(n1-1)+(1:6), 6*(n2-1)+(1:6)];
    fg = Ts{e}' * kls{e} * Ts{e} * u(dof);   % global end forces (as OpenSees eleForce)
    Mmax = max([Mmax, abs(fg([4 5 10 11]))']);
end
out = struct('Mmax_matlab', Mmax, 'Mmax_opensees', J.opensees.Mmax, 'rel_diff_M', abs(Mmax - J.opensees.Mmax) / J.opensees.Mmax, ...
             'dmax_matlab', dmax, 'dmax_opensees', J.opensees.dmax, 'rel_diff_d', abs(dmax - J.opensees.dmax) / J.opensees.dmax, 'nodes', nn, 'elements', size(el,1));
fprintf('frame: M %.6g vs %.6g (rel %.2e); d %.6g vs %.6g (rel %.2e)\n', Mmax, J.opensees.Mmax, out.rel_diff_M, dmax, J.opensees.dmax, out.rel_diff_d);
end
