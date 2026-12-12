
import sys
from pyenergyplus.api import EnergyPlusAPI
api = EnergyPlusAPI(); s = api.state_manager.new_state()
api.runtime.set_console_output_status(s, False)
sys.exit(api.runtime.run_energyplus(s, sys.argv[1:]))
