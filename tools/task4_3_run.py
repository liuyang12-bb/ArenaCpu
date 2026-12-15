"""Use the pinned single-thread process runner with the new adapters."""
from unittest.mock import patch

import task3_9_policy as native
import task3_9_run as replay
import task4_2_run as runner
from task2_8_prepare import read_json
from task4_2_policy import Adaptive
from task4_2_priority import adapter as priority
from task4_3_policy import adapter
import task4_3_matrix as m


def execute(base,arena,cell,sha):
    frozen=read_json(base/"freeze.json")
    cls=priority(Adaptive) if cell.policy=="priority" else adapter(frozen["primary"],cell.seed)
    with patch.object(replay,"matrix",m), patch.object(native,"Bridge",cls):
        replay.replay(base,arena,cell,sha)


if __name__=="__main__":
    # The launcher executes its own __file__ in a fresh worker, which also needs this entry point.
    with patch.object(runner,"m",m),patch.object(runner,"__file__",__file__),patch.object(runner,"execute",execute):
        runner.main()
