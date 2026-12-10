"""One-core ARM SE benchmark with a Raspberry Pi 5 reference clock/cache."""

import argparse

from gem5.components.boards.simple_board import SimpleBoard
from gem5.components.cachehierarchies.classic.private_l1_private_l2_cache_hierarchy import (
    PrivateL1PrivateL2CacheHierarchy,
)
from gem5.components.memory.single_channel import SingleChannelDDR4_2400
from gem5.components.processors.cpu_types import CPUTypes
from gem5.components.processors.simple_processor import SimpleProcessor
from gem5.isas import ISA
from gem5.resources.resource import BinaryResource
from gem5.simulate.simulator import Simulator


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--cpu", choices=("atomic", "timing", "o3"), required=True)
parser.add_argument("binary")
parser.add_argument("workload", nargs="+")
args = parser.parse_args()

cpu_types = {"atomic": CPUTypes.ATOMIC, "timing": CPUTypes.TIMING, "o3": CPUTypes.O3}
board = SimpleBoard(
    clk_freq="2.4GHz",
    processor=SimpleProcessor(cpu_type=cpu_types[args.cpu], isa=ISA.ARM, num_cores=1),
    memory=SingleChannelDDR4_2400(size="4GiB"),
    cache_hierarchy=PrivateL1PrivateL2CacheHierarchy(
        l1i_size="64KiB", l1d_size="64KiB", l2_size="512KiB"
    ),
)
board.set_se_binary_workload(BinaryResource(local_path=args.binary), arguments=args.workload)
Simulator(board=board).run()
