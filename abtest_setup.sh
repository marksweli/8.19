#!/bin/bash
cd /home/dministrator/work/8.18/GeoTaichi/example/mpm/ColumnCollapse
cp Mud08C1_twofluid.py Mud08C1_ABtest_PIC.py
sed -i "s/velocity_projection='PIC\/FLIP'/velocity_projection='PIC'/" Mud08C1_ABtest_PIC.py
sed -i "s/'SimulationTime': 1.0/'SimulationTime': 0.4/" Mud08C1_ABtest_PIC.py
sed -i "s/'SavePath': 'mud_twofluid_08C1'/'SavePath': 'mud_ABtest_PIC'/" Mud08C1_ABtest_PIC.py
grep -n "velocity_projection\|SimulationTime\|SavePath" Mud08C1_ABtest_PIC.py
