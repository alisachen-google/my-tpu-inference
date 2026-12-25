#!/bin/bash
# napfree.sh: chips of the nap ubench queue's OWN quota that are not reserved now, read live (the quota itself is read too:
# it was 256 until 2026-12-22 16:00 UTC and 0 after, when bookings took it). Launch only up to the first number.
# Prints "<free> nominal=<n> reserved=<n> borrowed=<n> pending=<n>". Zero or negative: do not launch (a launch would borrow, and
# a borrowing workload can take chips from other people's lower-priority jobs).
kubectl --kubeconfig $HOME/.config/cdk/kubeconfig-nap get clusterqueue ubench-regression-tests -o json | python3 -c "
import json,sys
q=json.load(sys.stdin)
nom=[int(x['nominalQuota']) for g in q['spec']['resourceGroups'] for f in g['flavors'] if f['name']=='tpu7x-flavor' for x in f['resources'] if x['name']=='google.com/tpu'][0]
r=[x for f in q['status'].get('flavorsReservation',[]) if f['name']=='tpu7x-flavor' for x in f['resources'] if x['name']=='google.com/tpu'][0]
print(nom-int(r['total']), 'nominal=%s reserved=%s borrowed=%s pending=%s' % (nom, r['total'], r.get('borrowed'), q['status'].get('pendingWorkloads')))"
