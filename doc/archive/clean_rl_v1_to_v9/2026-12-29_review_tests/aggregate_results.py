import json,glob,os,csv,sys
rows=[]
bad=0
for f in glob.glob('results/**/*.json',recursive=True):
    try: d=json.load(open(f))
    except Exception as e: bad+=1; continue
    if not isinstance(d,dict) or 'task_id' not in d or 'checkpoints' not in d: continue
    cps=d.get('checkpoints') or []
    cfg=d.get('config') or {}
    ex=d.get('extra_metrics') or {}
    last=cps[-1] if cps else {}
    rows.append(dict(
        path=os.path.relpath(f,'results'), dir=os.path.relpath(os.path.dirname(f),'results'),
        algo=d.get('algo'), arm=cfg.get('arm') or ex.get('arm') or cfg.get('algo_name') or '',
        task=d.get('task_id'), seed=d.get('seed'), budget=d.get('budget_steps'),
        last_step=last.get('step'), n_ckpt=len(cps),
        final_iqm=d.get('final_iqm_return'), final_mean=d.get('final_mean_return'),
        best_mean=d.get('best_mean_return'), succ=d.get('final_success_rate'),
        last_succ=last.get('success_rate'),
        std_ep=last.get('std_return'), wall=d.get('wall_time_sec'),
        num_envs=cfg.get('num_envs'), upd_every=cfg.get('update_every_env_steps'), iters=cfg.get('iters_per_update'),
        batch=cfg.get('batch_size'), sps=ex.get('steps_per_sec'),
        actor_gn=ex.get('actor_grad_norm'), critic_gn=ex.get('critic_grad_norm'), log_std=ex.get('final_log_std'),
        alpha=ex.get('final_alpha'), lam=ex.get('final_lam_phys'), mtime=os.path.getmtime(f)))
w=csv.DictWriter(open(sys.argv[1],'w'),fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(len(rows),'runs; unreadable',bad)
