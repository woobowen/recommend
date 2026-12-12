"""Rebuild the pilot tables, including zero results, from all raw domain files."""
import json
from statistics import mean
from pathlib import Path

from attest import attest
from budget import report
from replay import HERE, CONDITIONS, read, lines, replay

domains = ('beauty','toys','instruments')
data = {}
for d in domains:
    p=HERE/'results'/f'grid-bido-1212-{d}-r0'
    x=read(p/'result.json')
    data[d]=dict(folder=p,run=x,updates=lines(p/'updates.jsonl'),checks=read(p/'checks.json'),
                 history=read(p/'inputs.json')['axes'],attest=attest(p),replay=replay(p),budget=report(p),
                 profile=read(p/'lengths.json'), restore=read(p/'restore.json'),gpu=lines(p/'gpu.jsonl'))
for key in ('attest','replay','budget'):
    (HERE/(key+'.json')).write_text(json.dumps([a[key] for a in data.values()],indent=2,allow_nan=False)+'\n')

def table(headers, rows):
    out.extend(['|'+'|'.join(headers.split())+'|','|'+'---|'*len(headers.split())])
    for row in rows:
        assert len(headers.split())==len(row)
        out.append('|'+'|'.join(map(str,row))+'|')
    out.append('')

out=['# 三域工程预跑与单卡预算','',
     '以下来自 seed 42 的第一个验证周期，非正式实验。时间包含该次共享 GPU 的实际负载。完整精度见 [逐批复算](replay.json)、[预算明细](budget.json) 和 [有效配置差异](attest.json)。',
     '', '## 训练与验证','',
     '每域 100 次 Adam 更新，共 1,600 个微批。CE 是四码交叉熵之和，再对每次更新内的 16 个微批等权平均。fit 含验证与保存，作业时长由独立 runner 的接收和终态时间相减。','']
from datetime import datetime
def fit(d,a):
    x=a['run']
    u=a['updates']
    v=x['best_val']
    m=v['metrics']
    g=[e['grad_norm'] for e in u]
    j=read(a['folder']/'runner/query.json')
    duration=(datetime.fromisoformat(j['ended_at'])-datetime.fromisoformat(j['received_at'])).total_seconds()
    return [d,a['replay']['windows'],f"{u[0]['mean_ce']:.5f} → {u[-1]['mean_ce']:.5f}",
            f"{min(g):.4f}–{max(g):.4f}",f"{x['fit_seconds']:.2f}",f"{v['seconds']:.2f}",
            f"{m['val/loss']:.6f}",f"{m['val/recall@5']:.9f}",f"{duration:.2f}"]

table('域 实际窗口 CE首末 梯度范数 fit秒 验证秒 验证CE 验证R@5 作业秒',[fit(d,a) for d,a in data.items()])
out.append('每域 Normal 验证 2,048 行，beam 10。每条件测试 1,024 行，同一 checkpoint，缓存开启。各域每次验证和每个条件的原始文件均在对应 results 作业根。结果可在原生 evaluator 和独立逐行复算间交叉核对。')
out.extend(['','## 五条件与候选',''])
rows=[]
for d,a in data.items():
    for name,x in a['run']['test'].items():
        m=x['metrics']
        c=a['replay']['summaries'][name]['counts']
        rows.append([d,name,f"{x['total_seconds']:.2f}",*[f"{m['test/'+k]:.9f}" for k in
                    ('loss','recall@5','recall@10','ndcg@5','ndcg@10')],c['invalid'],c['distinct_legal'],c['duplicates']])
table('域 条件 测试秒 CE R@5 R@10 N@5 N@10 目录外槽/10240 不同有效商品 重复槽',rows)
out.extend(['每个条件的分母包含无命中用户，目录外槽不删补。相对变化在 Normal 为零时留 null。Beauty、Toys 的有效推荐非常集中，不能据早期零命中推断最终效果或置换不变性。对照历史 D 在第 100 步的全量验证，三域 Recall@5 分别约为 0.000179、0、0.055321，历史验证规模与预跑不同。详见 history 各域 training.jsonl 的首条 validated。','',
            '## 正确性与运行身份','',
            'B 取混长 8 人定向检查，Δ 为最大绝对差。每层的全部 6 个头都核过位置偏置和禁区。后码、SEP、PRED 三列为同权扰动末历史码、末 SEP 或 PRED 对首历史位的最大影响。末码扰动指历史条目内的第四个码。',''])
rows=[]
for d,a in data.items():
    x=a['checks']
    b=x['B']
    response=x['first_history_position_max_response']
    assert not any(response['D_with_B_weights'].values()) and response['B']['pred']==0
    assert len(b['layers'])==8 and all(e['max_forbidden']==0 for e in b['layers'])
    rows.append([d,*[f'{t:.7g}' for t in response['B'].values()],
                 max(t['max_protected_delta'] for t in b['target_perturbations']),
                 f"{max(t['max_logit_delta'] for t in b['forced']):.7g}",
                 f"{max(t['cache_vs_full_logits_max_abs'] for t in b['beam']['trace']):.7g}",
                 b['beam']['mismatched_slots'], x['archived_D']['beam']['mismatched_slots']])
table('域 后码 SEP PRED 未知目标Δ 强制前缀Δ 同父前缀Δ B槽差/80 D槽差/80',rows)
out+=['上表用 32-true、medium matmul 的原策略。结构、缓存父链、遮罩、两侧 padding、同形状反事实均检查精确关系。不同形状同前缀 logits 用预设 atol 0.005、rtol 0.001，保留差值和原始候选。随步长分化的自由生成候选需单看分数间隔。D 用原生类加载历史权重，另用 B 权重配 D 遮罩，三项首位扰动影响均严格为 0。','']
table('域 runner作业 最佳步 状态张量数 checkpoint字节 SHA-256',[[d,a['replay']['job'],a['run']['best_step'],
       a['restore']['optimizer_restored_states'],a['run']['checkpoint_bytes'],a['run']['sha256']] for d,a in data.items()])
out+=['每个域皆严格恢复模型和 Adam，核 optimizer 参数顺序、全部梯度与初始化一致性，验证错误身份会被拒绝。原生 D 回归仅为指定批的真实加载、因果性、四头 CE 与生成检查。未测完整训练重启后的 TF 随机流逐样本重放。','',
      '## 内存与长度','',
      '实测卡为 GPU 0，RTX 4090，24,564 MiB。下表从 PyTorch 读取 active allocated 与 reserved，单位 GiB。最后一列是 nvidia-smi 对本作业 PID 的离散采样最大 MiB。验证时 allocator 可能保留训练分配。测试含 teacher-forced loss 与生成，纯生成列来自独立长度探针。','']
rows=[]
for d,a in data.items():
    m=a['budget']['memory_bytes_unless_mib']
    rows.append([d,*[f'{m[k]/2**30:.3f}' for k in ('train','train_reserved','validation','test','generation')],m['process_sample_mib']])
table('域 训练 训练reserved 验证 测试 纯生成 进程采样MiB',rows)
rows=[]
for d,a in data.items():
    for k in ('generate','forward_backward'):
        ps={p['histories']:p for p in a['profile'] if p['mode']==k}
        rows.append([d,k,*[f"{max(ps[n]['allocated'])/2**30:.3f}" if n in ps else '缺' for n in (1,5,10,20)]])
table('域 探针 1件 5件 10件 20件',rows)
out+=['探针仅在五条件结束后运行。取 8 条最长测试历史按末段裁剪，生成 B=8、beam=10；前反传将同批平铺至 128，每个长度 5 次，不更新参数、不写回模型。探针不含驻留 Adam，训练真实峰值另取 1,600 个微批，包含最长 29 件的实际窗口。','',
      '## 正式预算与不确定性','',
      '按现有共享负载估计一个 B0 从头训练，含定期全量验证，另列同一最佳权重的五条件全量评价。区间为场景变化，不是置信区间或截止承诺。','']
def span(x):
    return f'{x[1]:.2f}（{x[0]:.2f}–{x[2]:.2f}）'
rows=[]
for d,a in data.items():
    b=a['budget']
    rows.append([d,a['history']['test']['rows'],b['planning_steps'][1],f"{b['steady_s']:.3f}",f"{b['validation']['seconds']:.1f}",
                 span(b['fit_hours']),span(b['evaluation_minutes']),f"{b['storage']['raw_bytes_with_repeated_val']/1e9:.2f}"])
table('域 测试人数 参考步数 秒/更新 全验证秒 训练小时 五条件分钟 输出GB',rows)
out+=['- 去掉前 10 次更新分离预热，用其余 90 次各 10 步分块，取总体均值与块均值上下界。按对应历史 D 的终步做中心情景。下界取历史 D 终步减一个 patience 窗口与已核 D 最短 5,900 的较小者，上界取终步加一窗口和历史 D 最长 7,300 的较大者。新方法实际收敛可能超出区间。','- 每 100 更新加一次全验证和实测周期额外时间。额外时间用 fit 减训练计时及验证，含存盘、日志和启动开销，逐周期重复略保守。验证和各测试条件按全量 TFRecord 顺序下 8 人批的最大历史件数分为 1–9、10–14、15–19、20 四组，按样本耗时和全域批数加权。首批超额、落盘与每条件装载分开计算。极端块按连续 16 批（含末段）估速。长度未覆盖的组用该条件去首批均值，逐组计数可查 budget.json。尾批按一个批次计。','- 估值针对同样的单卡和记录路径。共享任务变化、文件缓存、运行时碎片与 TF 数据流可让实际区间更宽。旧 D 的 2080 Ti 原始事件仅用于停止步、验证占比及量级交叉核对。对照训练小时为 11.56、12.88、10.93，五条件分钟为 26.58、21.47、30.28。不能据此声称 GPU 或方法加速。','- 输出按每次验证都存逐批记录、五条件逐槽记录、更新日志与一个最佳文件估计。额外留出临时新旧两份 checkpoint 和文件系统开销，正式排期建议按每域至少 3 GB 预留并按实际停止步调整。','- 本次 GPU 0 有约 2 GiB 其他进程，GPU 1 同期约占 22 GiB。建议正式首个 B0 单卡单 GRID 起跑。LLaMA 同卡时最多两个 GRID，先核具体任务的实测进程峰值和剩余显存再增至两个，显存不足则排队。不要只用张量 active 峰值算并发。','']
(HERE/'RESULTS.md').write_text('\n'.join(out))
