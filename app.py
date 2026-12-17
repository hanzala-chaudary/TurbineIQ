from importlib import reload

import monitoring
import monitoring_dashboard as dashboard
from operating_checks import VERSION

if getattr(dashboard, "VERSION", None) != VERSION:
    reload(monitoring)
    reload(dashboard)

dashboard.run(False)
