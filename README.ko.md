# multi-crane-rl (한국어)

**다중 모바일 크레인(50톤) 양중 스케줄링**을 다중 에이전트 강화학습(MAPPO)으로 푸는 연구·프로토타입 프로젝트입니다.

크레인 1대를 1개의 에이전트로 보고, 여러 양중물(lifts)을 가장 짧은 makespan으로 안전하게 끝내는 정책을 학습합니다. `pip install multi-crane-rl` 로 설치되는 파이썬 패키지와, 같은 시나리오 생성기(LCG)를 쓰는 브라우저 대시보드를 함께 제공합니다.

영문 문서: [README.md](README.md)

## 설치

```bash
pip install multi-crane-rl          # CPU PyTorch로 충분합니다
```

> 아직 PyPI에 올라가 있지 않다면 저장소에서 `pip install -e .` 로 설치해도 아래 내용은 동일합니다.

CUDA/MPS를 쓰려면 해당 플랫폼용 PyTorch를 먼저 설치한 뒤 `--device cuda`(또는 `mps`, `auto`)를 주면 됩니다.

저장소에서 개발할 때:

```bash
git clone https://github.com/minlee95333/multi_crane_rl.git
cd multi_crane_rl
pip install -e ".[dev]"
```

## 빠른 시작

```bash
# 1. 학습 없이 한 에피소드 엿보기 (휴리스틱 정책)
multi-crane-rl demo

# 2. 기준선 3종을 10개 seed로 (첫 점검용)
multi-crane-rl baselines --seed-count 10

# 3. MAPPO 학습 (150 episodes ≈ 15초, 노트북 CPU)
multi-crane-rl train --episodes 150 --outdir outputs/train

# 4. 저장된 모델을 보지 못한 seed로 평가
multi-crane-rl evaluate --model outputs/train/pytorch_mappo_model.pt \
  --seed-start 201 --seed-count 30
```

`demo`는 ASCII 간트 차트를 출력합니다.

```
policy=nearest seed=101 done=24/24 makespan=337.8 min hardMask=11

  C1 |###############################################.............|
  C2 |############################################################|
  C3 |########################....................................|
    0                                                      337.8 min
```

하위 명령은 `train`, `evaluate`, `baselines`, `demo`, `curriculum`, `repeat`, `sweep`, `compare`, `config` 입니다. 설정 파일을 고치지 않고 값을 바꾸려면 `--set`을 씁니다.

```bash
multi-crane-rl baselines --set num_cranes=4 --set num_lifts=36 --set reward.p_move=-0.05
```

## 파이썬 API

```python
from multi_crane_rl import load_config, make_env, MAPPOAgent, train

cfg = load_config(num_cranes=3, num_lifts=24)   # 내장 기본 설정 + 덮어쓰기
env = make_env(num_cranes=3, num_lifts=24)

obs, masks, state = env.reset(seed=101)         # obs: [cranes, K, 17]
result = env.run_policy("nearest", seed=101)
print(result["makespan"], result["hardMask"], result["done"], result["total"])

out = train(cfg, episodes=150, outdir="outputs/train")
agent = MAPPOAgent.load(out["modelPath"])
print(env.run_policy("mappo", model=agent, seed=201)["makespan"])
```

환경은 Gymnasium 의존성 없이 순수 파이썬입니다. `reset()` → `(obs, masks, global_state)`, `step(actions)` → `(obs, masks, global_state, rewards, done, info)`, `summary()` → 에피소드 지표(makespan, 완료율, travel/setup/move, soft 노출, `hardMask`, 이벤트 스케줄).

## 기준 결과

Stage-1(크레인 3 / 양중 24), 150 episodes 학습 후 greedy 평가. makespan은 낮을수록 좋고, `hardMask`는 실행 전에 차단된 hard 중첩 계획 수입니다(실행 0회).

본 적 있는 seed 101–110:

| 정책 | makespan | nearest 대비 | 완료율 | hardMask | travel | setup |
|---|---:|---:|---:|---:|---:|---:|
| MAPPO | **305.6** | **−13.4 %** | 100 % | 9.9 | 16.4 | 119.0 |
| nearest | 353.1 | — | 100 % | 17.9 | 16.5 | 145.0 |
| radiusPriority | 348.7 | −1.2 % | 100 % | 17.8 | 17.7 | 141.0 |
| random | 345.2 | +2.2 % | 100 % | 15.3 | 21.6 | 142.0 |

보지 못한 seed 201–230, 같은 체크포인트:

| 정책 | makespan | nearest 대비 | 완료율 | hardMask |
|---|---:|---:|---:|---:|
| MAPPO | 329.6 | −3.0 % | 100 % | 15.0 |
| nearest | 339.8 | — | 100 % | 14.5 |
| radiusPriority | 329.9 | −0.01 % | 100 % | 14.0 |

> **지금 상태를 정직하게.** 3개 seed 그룹 반복 검증([`artifacts/outputs_repeated/report_summary.md`](artifacts/outputs_repeated/report_summary.md))에서는 seen 개선(+12.1 %)은 안정적이지만 unseen 개선은 **없습니다**(−0.2 %, 사실상 nearest와 동등). 일반화 개선이 이 저장소에서 가장 값어치 있는 열린 문제이고, `good first issue` 후보로도 정리해 두었습니다([`docs/good-first-issues.md`](docs/good-first-issues.md)). 수치는 CPU에서 재현되며 실행마다 몇 % 흔들립니다. 저장된 산출물이 기준입니다.

## 핵심 설계

- **Action = Candidate-K 슬롯**: raw lift ID가 아닌 K=5개 후보 슬롯 인덱스. lift 수 M이 변해도 actor 차원이 동일 → curriculum learning 가능.
- **Hard 안전제약 = action mask**: 실제 양중반경이 시간상 겹치는 계획은 mask로 제거합니다. 선택된 슬롯이 불가능하면 다른 실행 가능한 lift로 재계획한 뒤, 그래도 없을 때만 idle이므로 `hardExecuted`는 항상 0이고 `hardMask`만 차단 횟수로 남습니다.
- **Soft 안전제약 = reward shaping**: `실제반경 + soft_buffer` 안의 근접 노출은 허용하되 벌점(`p_inter_soft`)을 줍니다. `sweep`이 이 계수를 훑습니다.
- **Type-shared actor**: "50톤 모바일 크레인" 한 종류라 모든 에이전트가 단일 actor weight를 공유 — 샘플 효율 ↑.
- **Best-checkpoint 보존**: 학습 중 주기적으로 seen-seed 평가 → makespan 최저 시점의 weight를 따로 저장.
- **두 엔진 시나리오 정합**: 동일 32-bit LCG로 seed 단위 직접 비교 (`fair_compare`).

### MAPPO 하이퍼파라미터 (`src/multi_crane_rl/data/config.yaml`)

| 항목 | 값 | 비고 |
|---|---|---|
| `num_cranes` / `num_lifts` | 3 / 24 | Stage-1 표준 |
| `fixed_duration` / `setup_time` | 25 / 10 분 | 양중 시간 / 재설치 시간 |
| `crane_radius` / `crane_speed` | 18 / 10 | 단일 작업 반경 / 이동속도 |
| `candidate_k` | 5 | top-K 후보 슬롯 |
| `gamma` / `gae_lambda` / `clip_eps` | 0.92 / 0.95 / 0.20 | PPO |
| `actor_lr` / `critic_lr` | 1e-3 / 2e-3 | |
| `hidden_dim` | 96 | 양 네트워크 |
| `eps_start` / `eps_end` | 0.35 / 0.05 | ε-greedy 선형 감쇠 |

## 저장소 구조

```
multi_crane_rl/
├─ src/multi_crane_rl/     # pip install multi-crane-rl 로 설치되는 패키지
│  ├─ env.py               # CraneSchedulingEnv, Crane, Lift
│  ├─ networks.py          # CandidateActor, CentralCritic
│  ├─ mappo.py             # MAPPOAgent (rollout, GAE-λ, PPO clip, save/load)
│  ├─ train.py             # train(), evaluate(), summarize()
│  ├─ evaluate.py          # 체크포인트 평가
│  ├─ baselines.py         # nearest / radiusPriority / random, demo
│  ├─ curriculum.py        # 2C/12L → 3C/24L → 4C/36L
│  ├─ experiments.py       # episode 예산별 반복 학습
│  ├─ repeated_validation.py  # seed 그룹 3개 반복 검증
│  ├─ reward_sweep.py      # reward 계수 격자 탐색
│  ├─ fair_compare.py      # browser-light vs PyTorch 비교
│  ├─ config.py            # load_config / make_env / 내장 기본 설정
│  ├─ report.py            # 텍스트 표, ASCII 간트
│  ├─ cli.py               # `multi-crane-rl` 진입점
│  └─ data/config.yaml     # 패키지에 포함된 기본 설정
├─ tests/                  # pytest (env 불변식, actor mask, CLI, config)
├─ examples/               # 바로 실행하는 예제 스크립트
├─ docs/                   # 패키지화 계획, good first issue 목록
├─ dashboard/              # 브라우저 대시보드 + 헤드리스 JS 러너
├─ artifacts/              # 저장된 실험 산출물(.pt, .json, .csv, 리포트)
└─ pyproject.toml
```

## 브라우저 대시보드

원형 프로토타입은 [`dashboard/`](dashboard/)에 그대로 있습니다. 파이썬 엔진과 같은 LCG 시나리오 생성기를 쓰고, Q-learning 기준선과 브라우저 내 경량 MAPPO가 들어 있습니다.

```bash
cd dashboard
python app.py            # → http://localhost:8000/index.html
npm test                 # 헤드리스 JS 스모크 테스트 (Node 18+)
```

좌측 패널에서 "학습 시작" → "정책 평가" / "Baseline 비교" / "Curriculum 1→2→3 학습". 학습된 모델은 "모델 저장 JSON"으로 export합니다.

외부 공개용 임시 URL은 `python dashboard/deploy_temp.py`(localtunnel) 또는 `python dashboard/deploy_ssh.py`(SSH 역터널)로 만듭니다. 인증이 없으므로 공개 중에는 민감한 데이터를 같은 포트에 두지 마세요.

## 결과물 위치

| 산출물 | 경로 |
|---|---|
| 학습 모델 | `artifacts/outputs/pytorch_mappo_model.pt` |
| 학습 검증 결과(전체 메타+seen/unseen+대표 episode) | `artifacts/outputs/pytorch_mappo_validation_result.json` |
| Learning curve CSV | `artifacts/outputs/learning_curve.csv` |
| 커리큘럼 단계별 best 모델 | `artifacts/outputs_curriculum_stable/L{1,2,3}_*_best_model.pt` |
| 반복 검증 요약 | `artifacts/outputs_repeated/report_summary.md` |
| Browser vs PyTorch 비교 | `artifacts/outputs_fair_compare/fair_comparison_report.md` |
| 브라우저-light 학습 결과 | `dashboard/curriculum_runs/current_rl_validation_result.json` |

새로 도는 학습은 기본적으로 `outputs/`(gitignore)에 저장됩니다. 저장소에 커밋된 `artifacts/`는 README 수치의 근거로만 씁니다.

## 메트릭 해석 순서

1. **makespan** — 가장 중요. 전체 양중 종료 시각.
2. **완료율 + HardMask 정상 작동** — 모든 lift가 끝났는가, hard overlap이 0회 실행됐는가.
3. **travel / setup / move** 효율 — 운영 비용 직결.
4. **soft 노출** — 허용 가능한 안전 반경 근접 작업. 실패가 아니라 보조 지표.
5. **reward** — 학습 신호일 뿐 절대 비교 기준이 아님.

## 개발과 기여

```bash
pip install -e ".[dev]"
pytest -q                 # CPU에서 약 10–20초
ruff check src tests examples
python -m build           # dist/ 에 wheel + sdist
twine check dist/*
```

CI는 테스트 매트릭스(Python 3.10/3.11/3.12), `ruff`, wheel 빌드·설치 확인, 대시보드 JS 문법·스모크 테스트를 돌립니다.

패키지화 경과와 기여자 유치 계획은 [`docs/packaging-roadmap.md`](docs/packaging-roadmap.md)에 정리해 두었습니다.

기여는 환영합니다. [`good first issue`](https://github.com/minlee95333/multi_crane_rl/labels/good%20first%20issue) 라벨이 붙은 이슈는 한 번에 끝낼 수 있는 크기로 잘라 두었습니다. [CONTRIBUTING.md](CONTRIBUTING.md), [`docs/good-first-issues.md`](docs/good-first-issues.md)부터 보세요.

## 인용과 라이선스

학술 작업에 쓴다면 [CITATION.cff](CITATION.cff)을 인용해 주세요(GitHub의 "Cite this repository").

MIT 라이선스 — [LICENSE](LICENSE).
