#!/usr/bin/env bash
# Turn one machine into a 2-node Slurm test cluster: two slurmd daemons (node1, node2)
# on loopback aliases, plus the existing slurmctld and munge. This is how the results
# in this repo were produced; on a real cluster, skip this and just sbatch the job.
#
# Requires: slurm (slurmctld, slurmd), munge already configured and running, root.
# Backs up /etc/slurm/slurm.conf, gres.conf and /etc/hosts before changing them.
set -euo pipefail
CONF=/etc/slurm/slurm.conf
ts=$(date +%Y%m%d%H%M%S)
cp "$CONF" "$CONF.bak-$ts"; cp /etc/hosts "/etc/hosts.bak-$ts"
[[ -f /etc/slurm/gres.conf ]] && cp /etc/slurm/gres.conf "/etc/slurm/gres.conf.bak-$ts"

grep -q " node1$" /etc/hosts || printf '127.0.0.11 node1\n127.0.0.12 node2\n' >> /etc/hosts

python3 - "$CONF" <<'EOF'
import re, sys
p = sys.argv[1]; s = open(p).read()
s = re.sub(r"(?m)^NodeName=.*\n", "", s)
s = re.sub(r"(?m)^PartitionName=.*\n", "", s)
s = re.sub(r"(?m)^GresTypes=.*\n", "", s)
s = re.sub(r"(?m)^SlurmdPidFile=.*$", "SlurmdPidFile=/run/slurmd-%n.pid", s)
s = re.sub(r"(?m)^SlurmdSpoolDir=.*$", "SlurmdSpoolDir=/var/spool/slurmd-%n", s)
s = re.sub(r"(?m)^SlurmdLogFile=.*$", "SlurmdLogFile=/var/log/slurm/slurmd-%n.log", s)
if "TreeWidth" not in s:
    s += "TreeWidth=65533\n"
s += ("NodeName=node1 NodeHostname=node1 NodeAddr=127.0.0.11 Port=17001 CPUs=8 RealMemory=40000 State=UNKNOWN\n"
      "NodeName=node2 NodeHostname=node2 NodeAddr=127.0.0.12 Port=17002 CPUs=8 RealMemory=40000 State=UNKNOWN\n"
      "PartitionName=debug Nodes=node[1-2] Default=YES MaxTime=INFINITE State=UP OverSubscribe=NO\n")
open(p, "w").write(s)
EOF
: > /etc/slurm/gres.conf
mkdir -p /var/spool/slurmd-node1 /var/spool/slurmd-node2

[[ -f /run/slurmctld.pid ]] && kill "$(cat /run/slurmctld.pid)" && sleep 2
slurmctld
for n in node1 node2; do
  [[ -f /run/slurmd-$n.pid ]] && kill "$(cat /run/slurmd-$n.pid)" 2>/dev/null && sleep 1
  slurmd -N "$n"
done
sleep 3
scontrol update nodename=node[1-2] state=resume 2>/dev/null || true
sinfo
