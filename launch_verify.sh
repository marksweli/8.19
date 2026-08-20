#!/bin/bash
cd /home/dministrator/work/8.18/GeoTaichi
export PYTHONPATH=/home/dministrator/work/8.18/GeoTaichi
setsid ~/miniconda3/envs/geotaichi_mud08c1/bin/python example/mpm/ColumnCollapse/Mud08C1_twofluid.py > /home/dministrator/work/8.18/GeoTaichi/run_verify_twofluid.log 2>&1 < /dev/null &
echo $! > /home/dministrator/work/8.18/GeoTaichi/verify.pid
sleep 1
echo "launched $(cat /home/dministrator/work/8.18/GeoTaichi/verify.pid)"
