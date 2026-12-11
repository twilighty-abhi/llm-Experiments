"""Sample Mac resource use every N seconds into a CSV (no sudo): CPU, load, memory, swap, GPU utilisation, power,
thermal warning level, and the RSS of the model processes. Runs until --until (epoch seconds) or until killed."""
import argparse, csv, os, re, subprocess, time


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return ''


def sample():
    r = {'t': round(time.time()), 'time': time.strftime('%H:%M:%S')}
    top = sh('top -l 2 -s 1 -n 0 | grep "CPU usage" | tail -1')
    m = re.findall(r'([\d.]+)% (user|sys|idle)', top)
    r.update({f'cpu_{k}': float(v) for v, k in m})
    r['load1'] = float(sh('sysctl -n vm.loadavg').split()[1])
    vm = sh('vm_stat')
    ps = int(re.search(r'page size of (\d+)', vm).group(1))
    pg = {k.strip(): int(v.strip().rstrip('.')) for k, v in re.findall(r'^([^:]+):\s+(\d+)\.?$', vm, re.M)}
    gb = lambda n: round(n * ps / 2**30, 2)
    r['mem_free_gb'] = gb(pg.get('Pages free', 0))
    r['mem_active_gb'] = gb(pg.get('Pages active', 0))
    r['mem_wired_gb'] = gb(pg.get('Pages wired down', 0))
    r['mem_compressed_gb'] = gb(pg.get('Pages occupied by compressor', 0))
    sw = re.search(r'used = ([\d.]+)M', sh('sysctl -n vm.swapusage'))
    r['swap_used_gb'] = round(float(sw.group(1)) / 1024, 2) if sw else None
    mp = re.search(r'free percentage: (\d+)%', sh('memory_pressure -Q'))
    r['mem_free_pct'] = int(mp.group(1)) if mp else None
    g = re.search(r'"Device Utilization %"=(\d+)', sh('ioreg -r -d 1 -c IOAccelerator'))
    r['gpu_util_pct'] = int(g.group(1)) if g else None
    b = sh('pmset -g batt')
    r['on_ac'] = int('AC Power' in b)
    bp = re.search(r'(\d+)%', b)
    r['battery_pct'] = int(bp.group(1)) if bp else None
    th = sh('pmset -g therm')
    tl = re.search(r'level\s*[=:]?\s*(\d+)', th)
    r['thermal_level'] = int(tl.group(1)) if tl else 0
    rss = sh("ps -axo rss=,command= | grep -E 'model_proxy|run.py|data_variants' | grep -v grep")
    r['model_procs_rss_gb'] = round(sum(int(l.split()[0]) for l in rss.splitlines() if l.strip()) / 2**20, 2)
    return r


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--every', type=int, default=20)
    ap.add_argument('--until', type=float, default=time.time() + 12 * 3600)
    a = ap.parse_args()
    fields = None
    while time.time() < a.until:
        t0 = time.time()
        try:
            r = sample()
            new = not os.path.exists(a.out)
            fields = fields or list(r)
            with open(a.out, 'a', newline='') as f:
                w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
                if new:
                    w.writeheader()
                w.writerow(r)
        except Exception as e:
            open(a.out + '.err', 'a').write(f'{time.ctime()} {e}\n')
        time.sleep(max(1, a.every - (time.time() - t0)))
