# MergedID_SCAnalyzer 전체 코드 리뷰 (한국어)

- 대상: branch `lxplus`, HEAD `30645f3` (2026-12-10 기준), git tracked 파일 333개 (Python 약 60개, 약 2만 줄 + condor 213개)
- 방법: 5개 영역(데이터 파이프라인 / 현행 multitask 모델 / 공용 허브·레거시 trainer / 평가·플롯 / Condor 인프라)으로 나눠 코드를 직접 읽고 리뷰. EOS 데이터는 열지 않았으므로 데이터 내용에 따라 달라지는 항목은 **(확인 필요)** 로 표시.
- ✔ 표시 = 리뷰 취합 후 코드에서 한 번 더 직접 확인한 항목.
- 심각도: **[보안]** · **[버그]** 결과가 틀리거나 크래시 · **[위험]** 특정 조건에서 조용히 틀리거나 손실 · **[개선]** · **[nit]**

---

## 1. 먼저 처리할 것 (Top findings)

| # | 심각도 | 위치 | 내용 |
|---|---|---|---|
| 1 ✔ | 보안 | `yeo.cc` (커밋 89e361d) | **Kerberos credential cache 바이너리가 git에 tracked, `origin/lxplus`(github.com/eoyun/MergedID_SCAnalyzer)에 push됨.** 파일 권한 600, 7월 3일 생성이라 티켓 자체는 만료됐을 가능성이 높지만 principal·세션키가 history에 영구히 남음. repo가 public인지 확인 필요(이 머신엔 `gh` 없음). 조치: `git rm --cached yeo.cc`, `.gitignore`에 `yeo.cc`, `krb5cc*` 추가, public이면 `git filter-repo`로 history 제거 후 force-push. 레포 안에 `KRB5CCNAME` 참조는 없음(확인). |
| 2 ✔ | 버그 | `multitask_common.py:105`, `train_multitask_cross_gun.py:132` | **DisCo 페널티가 dCorr²가 아니라 dCorr⁴.** `ab`가 이미 가중 dCov²인데 `power=2`가 `ab²/(aa·bb)`를 반환. docstring/커밋/help는 dCorr²라고 함. 배경 dCorr²≈0.01–0.1이면 페널티 1e-4–1e-2, 기울기도 2·dCorr²배로 줄어 **disco λ=1,10 캠페인의 실효 λ가 명목보다 5–50배 작을 가능성**. 수정: `power=1`(= `ab/sqrt(aa·bb)`, DisCo 논문 정의)을 기본으로. |
| 3 ✔ | 버그 | `train_multitask_cross_gun.py:328-337` (+ `train_multitask_{cross,image,track}.py`) | **`last.pt`에 갱신 전 `best_metric`이 저장됨.** epoch k에서 AUC 개선 → `last.pt`에는 이전 best → eviction 후 resume 시 epoch k+1의 더 낮은 AUC가 `best_model.pt`를 덮어씀. `run_job.sh`가 항상 `--resume-eos-dir`을 붙이고 retry가 있으므로 실제로 일어나는 경로. (`train_massreg_cross_gun.py`, `train_fusion_cross_attention.py`는 순서가 맞음.) |
| 4 ✔ | 위험 | `build_category_weights_gun_eval.py:75-100`, `eval_gunheavy.py:259` | **20 GeV eval 표본이 학습 데이터와 겹침.** eval selection은 ET≥20 gun/W/Z pool 전체에서 무작위 추출하고 학습 split을 빼지 않음. eval은 compact의 train/val/test를 모두 합쳐 사용. → gun 효율·gun mass MAE·학습 컷 이상 bkg fake rate에 학습 객체가 섞임. H→AA는 학습에 안 쓰였으므로 깨끗. (레거시 `build_eval_sample.py:105-113`도 동일.) 실제 겹침 비율은 학습/eval이 같은 raw 디렉터리를 쓰는지에 따라 다름(확인 필요). |
| 5 ✔ | 위험 | `multitask_common.py:70`, `train_multitask_cross_gun.py:183` | **기본 `--bce-norm mean`에서 BCE가 ~1e-6 스케일.** class weight 합이 1이라 `mean(w·l)`≈1e-6. Adam은 loss 전체 스케일에 불변이므로 공유 backbone 기울기는 사실상 MAE만 반영 → **λ 스캔(gunheavy_v2–v5, mreg_v*)은 거의 같은 실험이었을 가능성.** `wsum` 옵션이 이를 고치지만 기본값이 아직 `mean`, mreg trainer에는 옵션 자체가 없음. history의 bce/mae 비교로 검증 가능. |
| 6 ✔ | 위험 (확인 필요) | `track_point_transformer.py:45,53-54,85-91` | **track 좌표 grid가 512로 고정.** `build_track_point_cloud`가 `image_size`를 넘기지 않아 항상 `idx%512`, `idx//512`. 이미지 쪽 `sparse_to_dense`는 `IMAGE_TILE_SIZE`(768 가능)를 씀. dr03(48×48, `IMAGE_TILE_SIZE=768`) 데이터의 track idx가 768 grid라면 cross 모델의 track x/y가 틀림. 확인: dr03 compact에서 `max(EE_track_pt_*_idx) ≥ 262144`인지. (`draw_object_images.py:88-97`도 512 가정.) |
| 7 | 위험 | `train_resnet_image_classifier.py:1221`, `train_point_transformer_track_classifier.py:371`, `train_fusion_cross_attention.py:355` | `--eval-only`가 `--resume-eos-dir` 유무와 무관하게 **로컬 `best_model.pt`를 `unlink`**. 학습 run 디렉터리를 `--output-dir`로 주고 로컬에서 돌리면 유일한 모델이 삭제됨. |
| 8 | 위험 | `condor/wait_for_file.sh:5-7` (DAG gate) | xrdfs 부재·인증 실패·서버 오류를 모두 "파일 아직 없음"으로 처리 → 최대 6.5일 조용히 대기 후 하위 노드 전부 미실행. 반대로 이전 run의 `test_metrics.json`이 남아 있으면 즉시 통과해 낡은 모델로 eval. |
| 9 | 위험 | `condor/run_job.sh:38-40`, `pipeline/resume.py` | fresh start 수단 없음. 같은 `--output-dir`에 이전 `last.pt`가 있으면 인자가 달라도 그대로 resume(50 epoch 완료본이면 학습 없이 test만). `ck["args"]`는 저장만 하고 비교 안 함. |
| 10 | 위험 | DAG `RETRY 2` × `.sub max_retries=3` | 결정적 실패 시 노드당 최대 12회 GPU job. hold 시 `periodic_release/remove`가 없어 DAG가 무기한 정지할 수 있음(확인 필요). |
| 11 | 개선 | `make_dr_report.py:344-395` (`--thr-mode etbin`, 최신 커밋) | ET bin별 ECDF 이산화로 bin별 fake rate가 최대 +1/n 높게 나옴(n=200, WP 2.5% → 3.0%). ET별 threshold 표가 파일로 안 남음. 같은 표본으로 calibrate·평가해 bkg 곡선은 구성상 평탄(closure)인데 측정처럼 오차막대가 붙음. |
| 12 | 위험 | `build_compact_dataset.py:130-140` + `run_build_compact.sh:56` | 빌드가 중간에 죽으면 label/weight는 완전하고 image는 0인 compact가 남는데, `-f` 존재 확인 skip 때문에 다음 실행에서 완성본으로 취급. (Condor 래퍼는 로컬 빌드 후 xrdcp라 해당 없음, 로그인 노드 driver에 한정.) |

### 레포 위생 (확인 ✔)
- `.train_fusion_cross_attention.py.swp`(0 byte vim swap) tracked, `.gitignore`에 swp 규칙 없음.
- `condor/dag/remaining_eval.dag.condor.sub`(condor_submit_dag 생성물) tracked. `.gitignore`에 `condor/dag/*.dag.*`가 없어 `.condor.sub/.lock/.metrics/.rescue001`이 untracked로 쌓임(현재 git status의 14개 파일).
- `condor/eval_post.sub`가 `.hmass_cache.json`을 transfer하는데 이 파일은 gitignore 대상 → fresh clone에서 제출하면 hold.
- `run_holdout_fusion_pipeline.sh:79` 기본 `PYTHON_BIN=./.venv/bin/python`인데 `.venv` 없음.

---

## 2. 전체 구조 한눈에

### 2.1 현행 파이프라인 (gunheavy / dr0p2 / dr03)

```
raw h5 (EOS data/<tier>/{signal_dir, W, Z})
  │ build_category_weights_gun.py      SC-ET 컷, bkg 1M cap, pT-bin 균등 weight
  ▼ category_weights.h5
  │ build_compact_dataset_gun.py       이벤트 단위 stratified 80/10/10, image/track/pt/a_mass
  ▼ compact_<det>.h5
  │ train_multitask_cross_gun.py       CrossAttentionFusion + MultiTaskModel (cls + log m_A)
  │ train_massreg_cross_gun.py         (회귀 전용, asinh/DC)
  ▼ runs/<camp>/<run>/ (best_model.pt, last.pt, CSV, plots)
  │ build_category_weights_gun_eval.py → build_compact_dataset_gun.py   20 GeV 3-class eval 표본
  │ eval_gunheavy.py / eval_massreg.py  GPU 채점 → eval_predictions.npz
  │ make_dr_report.py (global / thrET50 / etbin) → regen_gunheavy_eval_hmass.py
  ▼ runs/<camp>_eval/<run>/
```
Condor: `condor/run_job.sh`(학습, scratch staging + EOS resume), `run_gun_*.sh`(weights/compact/eval), `run_eval_post.sh`(CPU post), DAG(`condor/dag/*.dag`)로 엮음.

### 2.2 파일 분류

| 분류 | 파일 |
|---|---|
| **현행 핵심** | `build_category_weights_gun.py`, `build_compact_dataset_gun.py`, `build_category_weights_gun_eval.py`, `pipeline/compact_manifest.py`, `pipeline/resume.py`, `energy_norm.py`, `multitask_common.py`, `train_fusion_cross_attention.py`(backbone), `train_multitask_cross_gun.py`, `train_massreg_cross_gun.py`, `track_point_transformer.py`(lib), `train_resnet_image_classifier.py`(공용 허브), `eval_gunheavy.py`, `eval_massreg.py`, `make_dr_report.py`, `regen_gunheavy_eval_hmass.py`, `condor/run_*.sh`, `condor/dag/*` |
| **현행 일회성/진단** | `inspect_eta_eb.py`, `draw_object_images.py`, `compare_dr0p2.py`, `plot_mass_flat_weights.py`, `make_kps_fall_2026.py` |
| **공용 유틸이지만 레거시 파일에 들어 있음** | `build_event_level_weights.py`(`robust_h5_open`, `PT_BIN_EDGES` 등), `build_compact_dataset.py`(`build_combined_manifest`), `build_pgun_compact.py`(`derive_event_mass`) |
| **레거시 (18-way v5–v10, cross_v1–v4, mreg_v*)** | `build_category_weights.py`, `build_eval_sample.py`, `patch_add_event_idx.py`, `train_point_transformer_track_classifier.py`, `train_fusion_{concat,ensemble,gbdt}.py`, `train_multitask_{cross,image,track}.py`, `eval_pgun.py`, `regen_{mreg_eval,pgun_plots,gunheavy_*}.py`, `regenerate_*.py`, `efficiency_at_fakerate.py`, `combine_wp_plots.py`, `plot_{eff_fake_combined,num_denom,v8_overlay,mass_linear}.py`, `pipeline/{categories,make_submit,collect_results}.py`, `pipeline/submit_*.sh`, `run_build_*.sh`, `build_pt200_data.sh`, `build_eval_20gev_data.sh`, `run_holdout_fusion_pipeline.sh` |
| **죽은 코드 / 실행 불가** | `build_sample_pt_weights.py`(호출처 없음), `train_regression.py`, `test_regression.py`, `torch_resnet_concat.py`(외부 경로 하드코딩, 채널 불일치로 크래시), `slim_raw.py`/`slim_all.py`(완료된 1회성) |

---
## 3. 데이터 파이프라인

### 3.1 현행 (gunheavy / dr0p2 / dr03)

#### `build_category_weights_gun.py` — stage 1
- **의도**: signal(`--signal-dir`, 기본 `particle_gun_heavy`, 예: `HToEleEle_dr03`) vs W/Z background의 객체 선택과 weight. pT 변수는 per-object reco SC ET(`SC_energyT_sum`(EB) / `EE_seed_energyT_sum`(EE)), hasADD는 `all`만.
- **사용법**:
  ```bash
  python3 build_category_weights_gun.py --input-dir /eos/user/y/yeo/4l/data/MiniAOD_cropped \
    --signal-dir HToEleEle_dr03 --pt-min 50 --output-path weights/.../category_weights.h5
  # 기본: --background-max-objects 1000000 (-1=전부), --seed 1234, --workers 16
  ```
  Condor: `condor/run_{gun,gunheavy,dr03}_weights.sh`.
- **입출력**: raw의 `eventId`, `{EB,EE}_ele_event_idx`, SC ET → `files/<split>/<stem>/{EB,EE}_weight_split`, `{EB,EE}_ele_event_idx`, `{EB,EE}_obj_pt`, `event_pt` + attrs(`pt_variable`, `pt_min`, `signal_dir`, bin edges).
- **핵심 로직**: spawn Pool로 메타데이터 병렬 스캔 → bkg는 detector별 ET≥pt_min pool에서 최대 1M 무작위, signal은 전부 → `w = 1/(N_nonempty_bins(class) · n(class,bin))` (class 합 = 1).
- **리뷰**:
  - [위험] L143-148 bin별 최소 개수 기준 없음 → 개체가 적은 bin(signal 저 ET, bkg 고 ET/overflow)의 소수 객체가 class weight의 ~1/20을 독차지(확인 필요: bin별 개수). trainer의 mflat/mptflat 경로에만 `min_count`가 있음.
  - [위험, 확인 필요] L103/118/127 bkg mask를 `stem`만으로 key → W와 Z에 같은 파일명이 있으면 충돌(덮어쓰기 또는 IndexError). `(split, stem)`으로 바꾸길 권장. 레거시 빌더 3개도 같은 패턴. 테스트 fixture는 `W_0`/`Z_0`라 못 잡음.
  - [개선] L225 `{EB,EE}_obj_pt`는 아무도 읽지 않음(compact 빌더는 raw에서 다시 읽음).
  - [nit] L67 `except Exception`이 schema 오류도 SKIP 처리 → signal 0개인 weight 파일이 써지고 다음 단계에서야 실패.
  - [nit] skip 집합이 EOS 상태에 따라 바뀌면 전역 index가 밀려 같은 seed로도 bkg 표본이 달라짐(재현성).

#### `build_compact_dataset_gun.py` — stage 2 (eval compact도 이것으로)
- **사용법**: `python3 build_compact_dataset_gun.py --weight-h5 W.h5 --detector ee --track-types Lost,PF,GSF --output-path out.h5` (train/val 0.8/0.1, seed 42, workers 16).
- **출력 schema**: `label weight pt(SC ET) a_mass file_idx object_idx(raw index) event_idx sample_code split sample_id raw_file`, calo(raw shape 그대로, 타일링 안 함), `ES_seed_plane{1,2}_energy`, `{EB,EE}_track_pt_{type}_{idx,val}`(vlen). attrs `pt_variable`, `sample_kind=gunheavy`.
- **핵심 로직**: `build_compact_dataset.build_combined_manifest`로 이벤트 단위 sample별 stratified split(detector별 독립) → 파일 단위 병렬 읽기, 직렬 쓰기. signal `a_mass` = 이벤트 내 A mass 평균(`build_pgun_compact.derive_event_mass`), bkg = 0.
- **하류**: `pipeline/compact_manifest.py` → `train_multitask_cross_gun.py`(회귀 mask `a_mass>0`), `eval_gunheavy.py`(`sample_id ∈ {gun,haa,background}`).
- **리뷰**:
  - [위험] L49, L158-161 worker에 try 없음 → `SkippableFileError` 하나로 수 시간짜리 빌드 전체가 죽음. `PROJECT_HANDOFF.md` §5의 "log+skip" 설명과 불일치.
  - [개선] L153-156 vlen을 행마다 쓰는 루프가 느리고, `imap_unordered`에 backpressure가 없어 결과가 메모리에 쌓임 → README Known issue "EE compact memory"의 원인.
  - [개선] `build_compact_dataset.py`와 ~90% 중복.

#### `build_category_weights_gun_eval.py` — 20 GeV 3-class eval 선택
- **사용법**: `--pt-min 20 --gun-cap 300000 --haa-cap -1 --background-cap 400000 --seed 1234 [--signal-dir ...]` → 이어서 `build_compact_dataset_gun.py`. Condor: `condor/run_gun{,heavy}_eval_compact.sh`.
- **출력**: gun weight 파일과 같은 layout, weight는 선택 1/미선택 0, `sample_id` = gun/haa/background.
- **리뷰**:
  - **[위험] 학습 데이터와 중복** (§1 #4).
  - [nit] README §9의 "`particle_gun_heavy` 하드코딩"은 낡은 서술. `--signal-dir`가 이미 있음. 단 `--signal-dir signal`을 주면 `"signal":"haa"` 매핑이 덮어써 gun class가 빔.
  - [nit] 모든 class/detector에 같은 seed, attrs에 cap·signal_dir 미기록.

#### `pipeline/compact_manifest.py`
- compact → `(FileEntry 1개, split별 manifest, code_to_sample)`. `object_idx`는 compact row. 현행 trainer/eval 전반이 사용.
- [nit] L12-14 `_h5_len`은 죽은 코드. [개선] `a_mass`를 싣지 않아 소비자마다 compact를 다시 엶.

#### `pipeline/resume.py`
- Condor eviction 대비 xrdcp로 `last.pt`/`best_model.pt` push/pull.
- [위험] L20 `subprocess.run`에 timeout 없음 → xrdcp hang 시 학습 무한 대기. [위험, 확인 필요] push가 원자적이지 않아 도중 evict 시 잘린 `last.pt`가 EOS에 남을 수 있음.

#### `energy_norm.py`
- image 셀 에너지 정규화 변형(`none|total|standardize|es_scale|max`) Dataset 서브클래스. `standardize`의 mu/sd는 checkpoint `args.energy_norm_stats`에 저장되고 `eval_gunheavy.py`가 읽음. 사용: `train_multitask_cross_gun.py --energy-norm total` 등.
- [nit] L47 `include_track=True`면 `none`에서도 예외. [nit] L38 sd 하한 1e-6 → 표본 3000개에 ES가 전부 0이면 값이 튈 수 있음(확인 필요).

#### `build_pgun_compact.py` (레거시 성격, 하지만 `derive_event_mass`는 현행이 import)
- mreg 모델의 회귀를 `particle_gun`(non-heavy)으로 평가하는 compact. `--detector eb --track-types ... --max-objects 60000`.
- [위험] L22 `GUN_DIR` 하드코딩, CLI 없음. [위험] L53 pt가 gen A_pT(현행 SC ET와 정의가 다름). [개선] L107 `object_idx`가 raw index가 아니라 compact row. [개선] `derive_event_mass`를 공용 모듈로 옮길 것.

### 3.2 레거시 18-way (gen A_pT, hasADD 3-mode)

#### `build_event_level_weights.py` — 사실상 **공용 유틸 허브**
- 원래는 event 기반 weight 빌더(`run_build_weights.sh`). 지금은 `robust_h5_open`(bounded FUSE open 15 s → xrdcp fallback, 4 round), `SkippableFileError`, `PT_BIN_EDGES`(0…2000+overflow, 22 bins), `find_bin_indices`, `derive_event_pt`, `scan_file_metadata`를 모든 빌더가 import.
- **리뷰**:
  - [버그, writer↔reader] L640-670 출력에 `{EB,EE}_ele_event_idx`가 없음 → 현재 reader(`build_event_registry`)에서 KeyError. `patch_add_event_idx.py`로 패치해야 사용 가능.
  - [위험] L29-43 FUSE open hang 시 non-daemon 스레드 leak → 메인 프로세스에서 호출하는 빌더가 출력을 다 쓰고도 종료 단계에서 멈출 수 있음(확인 필요).
  - [위험] L316/389/570 count/write pass는 plain `h5py.File` (EOS hang 무방비).
  - [nit] L171 기본 `--input-dir /home/eoyun/...`(다른 머신 경로).
  - [개선] `pipeline/io.py` 같은 곳으로 분리 권장.

#### `build_category_weights.py`
- 18-way stage 1. pT = gen event max A_pT를 모든 객체에 broadcast. `--hasadd-mode all|eq0|eq1 [--pt-min 50] [--background-max-events 1000000]`. eq1은 A0p4/A1, eq0은 H250_A10 제외. 호출: `run_build_category_weights.sh`, `condor/run_train_build.sh`.
- [개선] raw를 세 pass로 직렬로 열고 pass마다 skip 판정이 독립 → 파일이 pass마다 다르게 skip되면 bin 균등성이 깨짐. [nit] L15-17 미사용 import, L203 CLI 이름(events)과 attr(objects) 불일치. stem key 문제 동일.

#### `build_compact_dataset.py`
- 레거시 stage 2지만 `build_combined_manifest`(`parse_file_entries` → `build_event_registry` → `stratified_split_per_sample` → `build_object_manifest`)를 현행 gun 빌더가 재사용.
- [위험] L130-140 전체 shape 선할당 → 부분 파일이 그럴듯하게 남음(§1 #12). [위험] L45 실패 파일 skip 없음.

#### `build_eval_sample.py`
- 레거시 20 GeV eval(`weights/eval_20gev`): signal 전체의 20%(pT 컷 없음), bkg는 pT≥20 pool에서 min(1e6,N)의 20%. 호출: `build_eval_20gev_data.sh`, `condor/run_eval_build.sh`.
- [위험] L105-113 학습 데이터와 중복(현행과 같은 문제). [개선] subsample 코드가 4중 복제.

#### `patch_add_event_idx.py`
- 기존 weight 파일에 `{EB,EE}_ele_event_idx`를 넣는 1회성 migration: `python3 patch_add_event_idx.py W1.h5 W2.h5 --workers 16`.
- [nit] L55-56 길이 검사를 EB만 함. `"a"` 모드로 원본을 백업 없이 수정.

#### `build_sample_pt_weights.py` — **죽은 코드** (호출처 없음). bin/regex를 복사해 둠, signal class 합 = 질량점 수. 삭제 또는 `legacy/` 이동 권장.

#### `slim_raw.py` / `slim_all.py` — raw에서 full-detector 배열 제거(722 GB → 140 GB), 완료된 1회성.
- 사용: `slim_raw.py --src a.h5 --dst b.h5 --verify`, `slim_all.py --tier both --workers 12`.
- [위험] `slim_all.py:44-45` 로컬 slim만 검증하고 EOS로 copy한 결과는 크기도 확인 안 한 채 원본을 `os.replace` → FUSE write가 잘리면 원본 손실. 실패 시 `.slimtmp`가 EOS에 남음.

#### `dump_hasadd_entries.py` / `hasadd_summary.py` — hasADD 진단(객체 CSV 덤프 / sample별 0·1 개수표). plain h5py라 손상 파일에서 중단. `hasadd_summary.py`는 인자 없이 돌리면 AOD+MiniAOD 전체 raw 스캔(EOS 부하) → `--max-files` 사용.

#### `pipeline/categories.py`, `make_submit.py`, `collect_results.py`, `submit_train.sh`, `submit_fusion.sh`
- v6 시절 18/12/18 카테고리 정의와 condor `.sub/.txt` 생성기.
- [위험] `categories.py:8-10`에 `runs/v6` 경로 하드코딩, `submit_*.sh`는 실행할 때마다 `condor/train_track.*`, `train_image.*`, `fusion.*`을 **덮어씀** → 지금 실행하면 v6 경로로 제출되고 손으로 고친 동명 파일이 사라짐.

#### Shell drivers
| 스크립트 | 역할 | 소견 |
|---|---|---|
| `run_build_category_weights.sh` | tier×mode로 `build_category_weights.py` | usage에 `--pt-min` 누락, skip-existing 없음(weight만 재생성되면 compact와 어긋날 수 있음) |
| `run_build_compact.sh` | tier×det×mode로 `build_compact_dataset.py` | [위험] L56 `-f` skip이 부분 파일을 완성본 취급 |
| `build_pt200_data.sh` | pt200 weight+compact end-to-end (v9/cross_v3) | 위 두 문제 상속, 로그인 노드용 |
| `build_eval_20gev_data.sh` | `build_eval_sample.py` ×6 → compact | L21 `-f` skip 동일 |
| `run_build_weights.sh` | `build_event_level_weights.py` 래퍼 | 출력이 현재 reader와 비호환(patch 필요) |

### 3.3 `tests/`
- `conftest.py`: W/Z + signal 질량점 3개, 4×4 이미지, pt 25 단일 bin의 미니 tier fixture.
- `test_category_weights.py`(레거시 builder mode/제외/class 합=1), `test_compact_dataset.py`(레거시 compact 왕복, `load_compact_manifest`), `test_categories.py`(pipeline 카테고리 수), `test_multitask.py`(이산 질량 `sample_id_to_mass`), `test_parametrization.py`(track feature 차원, fusion feature 이름).
- 실행: LCG 환경에서 `python3 -m pytest tests/`.
- [개선] **현행 gun 파이프라인 테스트가 하나도 없음** (SC-ET weight, cap, `pt`/`a_mass`, 3-class `sample_id`). SC ET 키가 있는 fixture만 추가하면 커버 가능. stem 충돌 케이스도 없음.

---
## 4. 현행 모델·학습 코드

### `multitask_common.py` — multitask 공용 모듈
- **내용**: 질량 타깃(`transform_mass=np.log`, `inv_transform=np.exp`), 이산 sample_id → m_A 파싱(mreg용), 손실 3종, `MultiTaskModel`/헤드, 회귀 지표·플롯.
- **손실**:
  - `multitask_loss` (L64-73): `BCE = mean_i(w_i·l_i)` + `λ · Σ|μ − log m|·s / max(Σs,1)` (s = signal mask)
  - `multitask_loss_wsum` (L76-88): `BCE = Σw·l / Σw` (weight 절대 스케일 무관), MAE 동일
  - `distance_corr` (L91-105): Kasieczka–Shih 가중 이중중심화 distance correlation
- **모델**: backbone(head=Identity, feature F) 위에 `cls_head = Linear(F,1)`, `reg_head = Linear(F,F)→GELU→Dropout→Linear(F,1)`.
- **리뷰**:
  - **[버그] ✔ L105 `power=2` → dCorr⁴** (§1 #2).
  - **[위험] ✔ L70 `mean` BCE ~1e-6 스케일** (§1 #5).
  - [개선] 회귀 MAE에는 weight가 안 들어감 → `--flat-pt-mpt`/`--mass-flat-log`는 분류에만 적용. 의도라면 문서화.
  - [nit] L94 `n` 미사용.

### `train_multitask_cross_gun.py` — **현재 주력 trainer**
- **의도**: gunheavy, dr03, dr0p2(mptflat_bcefix, disco1/10, mflat, energy_norm 등) 캠페인. 회귀 타깃은 compact의 연속 `a_mass`.
- **사용법** (disco.dag 예):
  ```bash
  export IMAGE_TILE_SIZE=768   # 48x48 cropped(dr03)일 때만; 기본 512
  python3 train_multitask_cross_gun.py --detector eb --compact dr0p2_eb.h5 \
    --output-dir runs/X/cross_pt50_eb --track-types Lost,PF,GSF --backbone resnet18 \
    --epochs 50 --batch-size 64 --lr 1e-4 --lam 1.0 --flat-pt-mpt --bce-norm wsum --disco-lambda 1 [--no-es]
  ```
  | 인자 | 기본 | 의미 |
  |---|---|---|
  | `--lam` | 1.0 | 회귀(MAE log m) 가중치 |
  | `--bce-norm` | **mean** | `mean`(레거시, ~1e-6) / `wsum`(Σwl/Σw, 권장) |
  | `--disco-lambda` | 0 | 배경 score와 log ET 사이 DisCo 페널티 (0=끔) |
  | `--flat-pt-mpt` | off | (pT, log m/pT) 2D IPF 평탄화 (`--mpt-edges 1e-4,0.3,10`) |
  | `--mass-flat-log` | off | pT bin 안에서 log m 평탄화 (`--mass-flat-bins 9`, `--mass-flat-min-count 20`), `--flat-pt-mpt`와 배타 |
  | `--energy-norm` | none | `total|standardize|es_scale|max` |
  | `--no-es` | off | EE에서 ES plane 제거 (ee_noes 구성) |
  | `--resume-eos-dir` | — | 매 epoch checkpoint push/pull (`run_job.sh`가 자동 추가) |
  | `--d-model/--num-heads/--depth/--track-depth/--max-points/--dropout` | 256/4/2/2/16/0.1 | 모델 크기 |
- **입출력**: compact(`split,label,weight,pt,event_idx,sample_code,sample_id,a_mass`, attr `effective_pt_bin_edges`, image, track) → `best_model.pt`, `last.pt`(model/opt/sched/best_metric/history/args), `history.json`, `test_metrics.json`, `{val,test}_predictions.csv`(score,label,pt,m_true,m_pred,is_sig), ROC/score/`efficiency_vs_pt_test_bkg{2p5,05,10}_unw`, 질량 플롯.
- **핵심 로직**:
  - weight = compact weight × (선택 시) 평탄화 factor(signal만) → split별로 class 합 1로 rebalance. factor는 split마다 따로 계산(누설 없음).
  - 손실: `L = BCE_{mean|wsum}(cls; w) + λ·MAE(μ, log m_A)[a_mass>0] + λ_dc·dCorr(σ(cls_bkg), log ET_bkg; w_bkg/mean)` (배치 내 bkg ≥ 4일 때만).
  - AdamW + `ReduceLROnPlateau(max, ×0.5, patience 3)` on **비가중 val AUC**, AMP 없음 + TF32.
  - 끝나면 best 로드 → val에서 비가중 WP threshold(bkg fake 2.5/5/10%) → test에 적용.
- **리뷰**:
  - **[버그] ✔ DisCo dCorr⁴** (L132 → `multitask_common.py:105`).
  - DisCo의 다른 부분은 맞게 동작함(확인): 배경에만 적용, log ET는 데이터라 기울기는 score 쪽으로만, 배경 weight 평균 1 정규화.
  - [위험] dCorr는 배치 단위 V-통계량 → batch 64에서 배경 수십 개면 독립이어도 0이 아닌 편향, 분산 큼. bin 균등 weight 때문에 고-ET 소수 객체가 배치 D를 좌우할 수 있음(확인 필요).
  - [위험] best 선택과 LR scheduler가 val AUC만 봄 → 가장 덜 decorrelate된 epoch가 선택되기 쉬움. `val_disco`는 기록만. AUC − κ·dCorr 같은 결합 지표나 last epoch 고정 옵션 고려.
  - [위험] 실험 설계 교란: disco run은 `--batch-size 64`, 기준선 `dr0p2_mptflat_bcefix_v1`은 16. **batch 64 + λ=0 대조군이 없음** → disco 효과와 batch 효과를 분리 불가.
  - **[버그] ✔ L328-337 stale `best_metric`** (§1 #3).
  - [개선] resume 시 RNG 미복원, `ck["args"]` 비교 안 함.
  - [개선] val/test AUC가 비가중(`weight=ones`, L151) → 학습은 pT 균형인데 선택 지표는 ET 스펙트럼 차이를 그대로 반영.
  - [nit] NaN 가드 없음, 미사용 인자 `--weight-h5`/`--no-early-stopping`(early stopping 미구현), `history.val_loss`에 DisCo 항 포함되어 이전 run과 직접 비교 불가.
  - 질량 변환은 학습(log)과 평가(exp, `eval_gunheavy.py:285`)가 일치(확인).

### `train_massreg_cross_gun.py` — 회귀 전용 (massreg_dr0p2, massreg_dc_dr0p2)
- **의도**: gun signal만으로 질량 회귀(분류 헤드 없음). asinh 타깃 + domain continuation(CMS EGM-20-001 방식).
- **사용법**:
  ```bash
  python3 train_massreg_cross_gun.py --detector ee --compact dr0p2_ee.h5 --output-dir runs/massreg_dc_dr0p2_v1/cross_pt50_ee_es_dc2 \
    --track-types Lost,PF,GSF --backbone resnet18 --epochs 50 --batch-size 16 --target asinh --asinh-m0 1.0 --dc-min-mass -2
  ```
  `--target log|asinh`(기본 log), `--dc-min-mass`(<0이면 DC 활성, asinh 필요), `--dc-count-factor 2.0`, `--test-bkg-cap 100000`.
- **핵심 로직**: label 1 & a_mass>0만 남김 → (DC) train split 배경 단일전자를 pT bin별 층화 추출해 `U[dc_min, 0]` 라벨 부여(val/test 미접촉, 누설 없음) → 손실 `Σw|ŷ − T(m)|/Σw` → val loss로 선택. best 갱신 후 저장 순서가 올바름. `eval_massreg.py`가 ckpt args에서 target/m0를 읽어 변환 일치(확인).
- **리뷰**: [nit] L128 배경 ≥20인 pT bin이 없으면 `np.concatenate([])` ValueError. asinh vs log run의 val_loss는 단위가 달라 비교 불가. L434 `E.PLOT_EXT` 전역 변경. DC 라벨은 seed 고정 1회 추출(epoch마다 재추출 아님).

### `train_fusion_cross_attention.py` — backbone 정의 + 레거시 단일태스크 분류기
- **의도**: `CrossAttentionFusion`, `CombinedDataset`, `collate_combined` 정의(모든 cross 계열이 import). 스크립트로 실행하면 cross_v1–v4용 단일태스크 분류기.
- **모델 구조**:
  - 이미지: `tile_to_square`로 S(512/768) → ResNet(avgpool/fc 제거) → `[C_f, S/32, S/32]` → 1×1 conv → Ni 토큰(256 @512, 576 @768) + `img_type`
  - 트랙: `trk_in` MLP → null 토큰 prepend → pre-LN TransformerEncoder(padding mask) → `+trk_type`
  - depth번 양방향 pre-LN cross-attention(img←trk, trk←img 동시 갱신)
  - 풀링: 이미지 mean, 트랙 null 포함 masked mean → concat → LayerNorm → feature 512
- **사용법(레거시)**: `python3 train_fusion_cross_attention.py --detector eb --weight-h5 ... --compact ... --output-dir ... --track-types GenTrk --backbone resnet18 --epochs 50 --no-early-stopping --batch-size 16 [--eval-only --eval-suffix _20GeV_sample]`
- **리뷰**:
  - [위험] L355 `--eval-only`가 `best_model.pt` 무조건 삭제 (§1 #7).
  - [개선] 이미지 토큰에 positional embedding 없음(의도라고 문서화됨). 트랙은 x/y feature가 있지만 이미지 토큰은 암묵적 위치 정보뿐 → 2D sin/cos PE ablation 가치 있음.
  - [문서 오류] `docs/gunheavy-model-code-review.md`의 "Ni=1 image token" 서술은 틀림(실제 256/576).

### `train_multitask_cross.py` / `train_multitask_image.py` / `train_multitask_track.py` — 레거시 mreg_v1–v5
- **의도**: H→AA 이산 질량(0.4/1/2/5/10 GeV)으로 학습하던 multitask 3종(cross / ResNet image / point transformer track). 회귀 타깃은 `sample_id` 파싱.
- **사용법**: `python3 train_multitask_cross.py --detector eb --weight-h5 ... --compact compact_pt50/AOD_eb_all.h5 --output-dir runs/mreg_v5/... --track-types GenTrk --backbone resnet18 --epochs 50 --batch-size 16 --lam 0.01` (image: `--model resnet50 [--no-es] [--no-track-channels]`, track: `--embed-dim 128 --depth 4 --max-points 16 --batch-size 64`).
- **리뷰** (3개 공통): [위험] `mean` BCE만 가능(λ 스캔 무의미 가능성), [버그] stale `best_metric`(cross L170-178, image L154-162, track L164-169), [nit] `--weight-h5` required지만 미사용.

---

## 5. 공용 허브와 standalone/레거시 trainer

### `train_resnet_image_classifier.py` — 이름은 image trainer, 실제로는 **레포 전체의 공용 라이브러리**
- **trainer로서** (v5–v10 image 캠페인, 현재는 baseline):
  ```bash
  python3 train_resnet_image_classifier.py --detector ee --weight-h5 <w.h5> --compact <c.h5> --output-dir runs/vX/image_... \
    --track-types Lost,PF,GSF --model resnet50 --no-track-channels [--no-es] [--normalize-channels] \
    --epochs 50 --no-early-stopping --batch-size 16 --lr 1e-4
  # 20 GeV eval: ... --eval-only --eval-suffix _20GeV_sample
  ```
  기타 `--threshold-mode {max-f1,youden}`, `--monitor {auc,f1}`, `--patience`.
- **핵심 로직**: `DetectorObjectDataset`(L664, h5 handle LRU 32) → 채널 순서 calo, ES1, ES2, track×N → `tile_to_square`(nearest-repeat, S로 나누어떨어져야 함) / `sparse_to_dense` → `preprocess_channel` = `log1p(clip(x,0))` (+v7 per-image [0,1]) → `build_resnet`(torchvision, `weights=None`) → `weighted_bce_loss = Σw·BCE/Σw`.
  - 가중 WP: `choose_threshold`(val max-F1/Youden) → test.
  - 비가중 WP: `threshold_for_bkg_eff_unw` = val bkg score의 (1−target) quantile → test (`save_unweighted_test_plots`). 20 GeV eval은 샘플 자신의 bkg로(`save_eval_sample_plots`).
  - 효율 오차: 가중 이항(Wald). 분모 0이면 NaN, 플롯에서 skip.
- **import 시점 전역 상태**: TF32 on(L26-27), `MPLCONFIGDIR`, `rcParams`, `PLOT_EXT=".png"`(L409), **`IMAGE_TILE_SIZE`를 import 때 env에서 고정**(L217). 30개 넘는 모듈이 import하므로 helper 하나를 바꾸면 모든 캠페인 플롯이 바뀜.
- **주요 helper와 importer**:
  | helper | importer |
  |---|---|
  | `DetectorObjectDataset`, `image_in_channels` | 모든 fusion/multitask/massreg trainer, eval_{gunheavy,massreg,pgun}, energy_norm |
  | `build_resnet` | fusion_{concat,cross_attention,ensemble}, multitask_image, eval_pgun |
  | `save_unweighted_test_plots`, `save_roc_plot`, `save_score_distribution` | 거의 모든 trainer, regen_* |
  | `compute_efficiency_by_pt`, `save_efficiency_plot` | track/fusion trainer, efficiency_at_fakerate, regenerate_efficiency_plots, regen_gunheavy_train_plots |
  | `rebalance_manifest_class_weights` | track trainer, ensemble, multitask_*, plot_mass_flat_weights |
  | `parse_file_entries`, `build_event_registry`, `build_split_event_maps`, `build_object_manifest` | build_compact_dataset, track trainer, ensemble |
  | `cms_label` | multitask_common, eval_*, make_dr_report, inspect_eta_eb, compare_dr0p2 등 |
- **리뷰**:
  - [위험] L1221 eval-only `best_model.pt` 삭제 (§1 #7).
  - [버그] L495, L522 `save_unweighted_test_plots`가 `min_denom=20`을 받고도 `save_efficiency_plot`에 안 넘김 → 학습 시점 `_unw` 효율 플롯에 분모 몇 개짜리 고-pT bin이 0/0.5/1 spike로 그려짐(오차막대도 Wald라 0). 모든 trainer의 `*_unw` 효율 플롯에 영향. eval 경로(L551)는 정상.
  - [개선] L381-392 Wald 오차는 eff=0/1에서 0 → Wilson/Clopper-Pearson 권장.
  - [개선] `test_metrics.json` AUC는 가중, `roc_test_unw.png` AUC는 비가중 → 숫자가 다르다는 점을 문서화.
  - [nit] `PLOT_EXT`가 비가중 플롯에만 적용(나머지는 `.png` 하드코딩). eval-only에도 `--weight-h5` required. eval 시 모델 구성을 ckpt가 아니라 CLI에서 재구성 → `--normalize-channels`를 빼먹으면 shape가 같아 **조용히** 잘못된 입력.

### `track_point_transformer.py` — track 라이브러리 (현행도 사용)
- track → point `[x, y ∈ [-1,1], log1p(pT), one-hot(collection)]` (dim 3+n_types), `max_points` 초과 시 pT 큰 순으로 자름, CLS token + pre-LN TransformerEncoder + MLP head. CLS가 항상 유효해 track 0개여도 NaN 없음.
- **리뷰**: **[위험, 확인 필요] ✔ 좌표 grid 512 고정** (§1 #6). [nit] `weighted_bce_loss` 허브와 중복 정의, 기본 `TRACK_TYPES=("GSF","PF","Lost")`가 image 쪽(`Lost,PF,GSF`)과 순서 반대, import 시 TF32 전역 설정.

### `train_point_transformer_track_classifier.py` — track 단독 분류기 (v6–v10 "track" 12 run, 현재 baseline)
- `python3 train_point_transformer_track_classifier.py --detector eb --weight-h5 ... --compact ... --output-dir ... --track-types GSF,PF,Lost --max-points 16 --embed-dim 128 --depth 4 [--eval-only ...]` (AOD는 `GenTrk`). predictions CSV에 `n_{type}`, `sum_pt_{type}` 열 추가 → ensemble/GBDT 입력.
- 리뷰: [위험] L371 eval-only 삭제, [개선] eval 시 `max_points`/`log_track_pt`를 ckpt가 아닌 CLI로 → 다르면 조용히 다른 입력. [nit] `POINT_FEATURE_DIM` 미사용.

### `train_fusion_ensemble.py` — score-level stacking (v6 fusion 18 run, 레거시)
- `--image-run-dir --track-run-dir --output-dir [--prediction-source auto|csv|rescore]`. 두 run의 val 예측을 (file_idx, object_idx, event_idx)로 정렬, feature 8개(image_logit, track_logit, log1p n/sum_pt × type)로 가중 LogisticRegression.
- 리뷰: [위험] val을 base checkpoint 선택·LR fit·threshold에 세 번 사용 → `fusion_val_auc` 낙관적(test는 유효). [확인 필요] track score에 NaN이 있으면 LR fit 크래시. [nit] legacy run_config 기본 track 순서가 반대.

### `train_fusion_concat.py` / `train_fusion_gbdt.py` — ad-hoc 실험 (condor 참조 없음)
- concat: 고정된 image/track encoder embedding을 concat해 MLP head만 학습(`--image-ckpt --track-ckpt --compact --weight-h5`).
  - [버그] L208-213 image ckpt의 `normalize_channels`, track의 `log_track_pt`를 Dataset에 전달 안 함 → v7 ckpt에서 조용히 다른 입력. [위험] L205 class rebalance 누락. [버그] val AUC가 계속 NaN이면 `load_state_dict(None)` 크래시. resnet50 embedding 캐시 ~8.7 GB/1M 객체.
- gbdt: ensemble feature로 `HistGradientBoostingClassifier`. [개선] `save_unweighted_test_plots` 미호출 → `_unw` WP 플롯 없음. [위험] threshold in-sample 편향.

### `train_regression.py` / `test_regression.py` / `torch_resnet_concat.py` — 외부에서 온 legacy mass regression, **lxplus에서 실행 불가**
- 13채널 125×125 jet image, 커스텀 2-stage ResNet + seed iphi/ieta concat, MAE. 입력 경로 `/bighome/cccrovella/...` 하드코딩, `__main__` guard 없음.
- [버그] `test_regression.py:58-60` 데이터 1채널 vs `:93` 모델 13채널 → 즉시 크래시. `m0_scale` train 1.2 / test 1.1, zero-suppression 0.5 / 1e-2 불일치. `train_regression.py:262-271` hist2d가 epoch마다 누적. validation에 `no_grad`/`eval()` 없음. 주석에 개인 이메일(L276).
- 권장: 삭제 또는 `legacy/`로 이동.

---
## 6. 평가·플롯·리포트

### 6.1 현행 평가 체인

#### `eval_gunheavy.py` — multitask 모델 GPU 채점 (eval workflow step 1, plot 헬퍼 모듈 겸용)
- **사용법**: `python3 eval_gunheavy.py --detector ee --compact eval_ee.h5 --run-dir runs/<camp>/<run> --output-dir runs/<camp>_eval/<run> [--no-es]` (Condor: `condor/run_gun_eval.sh`, DAG `eval_gun.sub`)
- **입출력**: `best_model.pt`(energy_norm은 ckpt args에서), eval compact, `history.json` → `eval_predictions.npz`(score, pt, a_mass, m_pred, sample_id), `eff_fake_9curve_20GeV`, `mass_pred_vs_true_linear_gun{,_0to10,_0to5}`, `mass_pred_dist_signal`, `score_distribution_3class`, `roc_{log,linear}`, `training_history`, `eval_summary.json`.
- **핵심 로직**: score = sigmoid(cls), m_pred = exp(reg). 9curve = **global** WP threshold `quantile(score[bkg], 1−wp)`, pass `>=`, 비가중, `[lo,hi)` ET bin, n<20 생략, 정규근사 오차.
- **리뷰**:
  - [위험] ✔ L259 train/val/test 전체 사용 → 학습 데이터 중복 (§1 #4).
  - [위험, 확인 필요] L137, L168 `mass_pred_dist_signal` ylim (0,1) 고정 → 0.25 GeV bin density 피크가 1을 넘으면 잘림(해상도 좋은 모델일수록 손해).
  - [위험] L50-56 아키텍처 인자를 ckpt가 아닌 CLI 기본값에서 → `--max-points`는 불일치해도 조용히 지나감(현재는 둘 다 16).
  - [nit] 표시 n과 실제 그린 점 수 불일치 가능, `extra_ch=0` 중복, 9curve 범례가 H-mass 부분집합을 반영 안 함.

#### `eval_massreg.py` — 회귀 전용 run 채점
- `python3 eval_massreg.py --detector eb --compact eval_eb.h5 --run-dir ... --output-dir ...` (Condor `run_massreg_eval.sh`). ckpt의 target(log/asinh)·m0로 역변환. 출력: npz(score 없음), 질량 플롯, `eval_summary.json`(MAE, H→AA 질량점별 median·q16/q84·bias·resolution, 음수 예측 비율).
- 리뷰: [nit] L147 `mae_haa`에 isfinite 필터 없음, 음수 예측은 플롯 범위 밖으로 빠지고 JSON에만 기록, `nominal_point` 중복 구현. [위험, 미래] energy_norm 미처리(massreg에 옵션 추가 시 불일치).

#### `make_dr_report.py` — 표준 post-eval 리포트 (step 2), **최신 `report_thrETbin` 포함**
- **사용법**: `python3 make_dr_report.py --campaign dr0p2_v1 --eval-compact-dir compact_dr0p2_eval [--thr-min-et 50 | --thr-mode etbin] --mass-split 10 --vs-mass --collapse <run>` (Condor `condor/run_eval_post.sh`, `eval_post_etbin.{sub,txt}`)
- **입출력**: `eval_predictions.npz`, eval compact(row 순서 재구성·검증), gen-dR 캐시 `eval_<det>_adr.npy`(없으면 raw로 생성), 학습 run의 `efficiency_vs_pt_test_bkg*_unw.json` → `report/`, `report_thrET50/`, `report_thrETbin/`, `diagnostics/`의 PNG/EPS (JSON 없음).
- **핵심 로직**:
  - global: `thr = quantile(score[bkg 또는 bkg&ET≥thr_min_et], 1−wp)`, pass `>=`.
  - etbin (`etbin_calibrate`, L344-364): `PT_BIN_EDGES_WITH_OVERFLOW`(0,20,30,…,inf) 구간을 bkg ≥200개 되도록 병합 → 그룹마다 score를 bkg ECDF로 변환 → calibrated score에 global quantile = raw score에 ET 의존 threshold. 커버리지·병합 로직은 맞음.
  - 효율: `[lo,hi)`, 분모 <20 생략, 정규근사 오차. signal = `haa & adr < 0.2`.
- **리뷰**:
  - [개선] L363 ECDF 이산화로 그룹별 fake rate 최대 +1/n 상향 (n=200, WP 2.5% → 3.0%). 그룹별 raw `np.quantile(score[bkg&m], 1−wp)`를 직접 쓰거나 mid-rank `(k−0.5)/n`.
  - [개선] L390-395 ET별 threshold 표 미저장 → `report_thrETbin/thresholds.json`(group, n_bkg, WP별 raw thr) 권장.
  - [위험/해석] 같은 bkg로 calibrate·평가 → bkg fake 곡선은 구성상 WP(closure). 오차막대 때문에 측정처럼 보이고, 고-ET 그룹 threshold 통계 요동(n=200에서 상위 5개로 결정)은 signal 효율 오차에 반영 안 됨. bkg를 반으로 나눠 calibrate/평가하거나 범례에 "by construction" 표기.
  - [nit] `--thr-mode etbin`이 `--thr-min-et`를 조용히 무시, 9curve 범례에 etbin 표기 없음, docstring 낡음, `DR_EDGES`(1e-4~)·`MASS_EDGES`(~12)가 gun 일부를 축 밖으로.

#### `regen_gunheavy_eval_hmass.py` — H 질량(250/750/2000)별 재작도 (step 3)
- `python3 regen_gunheavy_eval_hmass.py --compact-dir compact_dr0p2_eval --hmass 750 [--eps] <eval_dir>`. raw h5의 `sample_H_mass` attr을 `.hmass_cache.json`에 캐시. 출력 `H<m>/` 아래 질량 분포, 9curve, score, ROC, `eff_vs_dr_bkg*`.
- 리뷰: [개선] row 순서 재구성이 `make_dr_report.loader_order`와 이중 구현(둘 다 검증은 함). [nit] 캐시가 Condor sandbox에서 갱신되고 stage-out 안 됨, 기본 경로 gunheavy_v1 하드코딩.

### 6.2 현행 일회성/진단

#### `inspect_eta_eb.py` (최신 커밋 4개)
- **의도**: EB 70–100 GeV 효율 dip이 |η| 경계(1.3–1.479), 특정 dR(0.08–0.12), m_A 25–50 중 무엇과 관련 있는지 보는 진단.
- **사용법**: `python3 inspect_eta_eb.py --campaign dr0p2_mptflat_v1 --run cross_pt50_eb --eval-compact-dir compact_dr0p2_eval --wp 5` → `runs/<camp>_eval/<run>/inspect_eta/*`.
- 로직: global WP `quantile(score[bkg & pt≥50], 1−wp)`, η bin 0.1, |η| 넓은 bin [0,0.3,…,1.4,1.479], 저통계 bin은 NaN으로 선 끊음.
- **리뷰**:
  - [위험] L66 **`eval_eb_sceta.npy`를 만드는 코드가 레포에 없음**(`git grep sceta` → 이 파일뿐). 캐시가 지워지면 재현 불가, row 정렬도 미검증.
  - [위험, 확인 필요] L30-31, L156 |η| 상한 `<1.479` → SC η가 1.479를 약간 넘는 EB 객체가 슬라이스에서 조용히 빠짐(경계 연구인데).
  - [nit] L165-166 `xe` 계산 후 미사용, signal 정의가 report와 다름(dR 컷 없음, 영향 미미), min_n 5–8 bin에 정규근사 오차.

#### `draw_object_images.py`
- 선택한 eval 객체의 calo 32×32 + track 위치를 25개씩 페이지로 그려 PASS/FAIL 육안 확인. `--campaign --run --et-min 70 --et-max 100 --dr-min 0.08 --dr-max 0.12 --m-min 25 --m-max 50 --n 100 [--sample gun|haa|background]`.
- [위험, 확인 필요] L88-97 512 grid·32×32 하드코딩 → 48×48(768) 캠페인에서 위치 틀림, 서브셀 반 칸 치우침. [nit] 객체마다 raw h5를 따로 엶(EOS 접근 n번).

#### `compare_dr0p2.py`
- dr0p2 multitask 3종(가중치 방식별) eff vs m_A, massreg 5종(log/asinh/dc1–3) median response 비교. 인자 없음, 출력 `/eos/.../runs/dr0p2_comparison/`.
- [위험] run 목록 하드코딩, 하나만 없어도 전체 중단. [nit] H→AA 점 오차막대 없음.

#### `plot_mass_flat_weights.py`
- `--mass-flat-log`/`--flat-pt-mpt` 가중치 검증 플롯(trainer 함수로 원래/평탄화 weight 재계산). `--scheme logm|ptmpt --split train --bins 9 --min-count 20`.
- [nit] logm 플롯에 overflow 포함 표기 없음, `for EXT in …`이 global 변경.

#### `make_kps_fall_2026.py`
- KPS Fall 2026 포스터용(gunheavy_v1, H→AA는 H=2000만, 2:1 비율). [nit] 범례에 H2000 표기 없음, 출력 경로 하드코딩.

### 6.3 레거시 재작도·WP 후처리

| 파일 | 의도 / 사용법 | 주요 소견 |
|---|---|---|
| `regen_gunheavy_eval_plots.py` | gunheavy_v1 eval 플롯을 npz에서 재작도. `[--eps\|--pdf\|--png] [eval_dir ...]` | [위험] score 없는 massreg npz에서 KeyError(L173), history 경로 `.replace("_eval")` 취약, eval_gunheavy 플롯 블록 복붙 |
| `regen_gunheavy_mass.py` | 학습 시점 질량 플롯을 0–60 GeV로 재작도(test CSV) | [개선] 여전히 `np.clip` → 경계 쌓임(L52, L61) |
| `regen_gunheavy_train_plots.py` | 학습 ROC/score/WP 효율 재작도, **기본 .eps** | [위험] L167 val CSV 없으면 test로 조용히 대체(threshold가 test에서), README "기본 PNG"와 불일치 |
| `regen_mreg_eval.py` | mreg_v1–v5 전체 플롯 세트 재생성. `[--eps] [--dpi N] mreg_v1 ...` | [위험] L59 같은 val→test 대체, L39 no-op 코드, 구형 CSV 분기는 `--eps`여도 .png |
| `regen_pgun_plots.py` | mreg_v1 pgun 플롯 재작도 | `E.PLOT_EXT` 전역 변경, eval_pgun 문제 상속 |
| `eval_pgun.py` | mreg 모델을 연속 질량 particle gun에 적용. `--model-type {image,track,cross} --detector --run-dir --compact --output-dir` | [위험, 확인 필요] L176 `torch.load`에 `weights_only=False` 없음(torch≥2.6에서 UnpicklingError 가능), test split만 읽음, clip으로 경계 쌓임 |
| `regenerate_efficiency_plots.py` | v5 eff vs pT 재작도(저장된 threshold). `--runs-root .../v5 [--unweighted]` | 기본 root 하드코딩 |
| `regenerate_roc_score_unweighted.py` | v6 비가중 ROC/score 재생성 | 기본 root 하드코딩, PNG만 |
| `efficiency_at_fakerate.py` | 고정 fake rate WP(기본 10%)에서 eff vs pT. `--runs-root --target 0.05 [--basis test] [--unweighted]` | [nit] 실현 fake rate가 target보다 약간 큼(docstring "≤ target"과 반대), basis=test여도 "val" 출력 |
| `combine_wp_plots.py` | 18-way 20 GeV WP 3개 JSON → signal/bkg overlay 2장 | [위험/정책] 인자 없으면 `/eos/.../runs/*/*/` 전체 glob(lxplus 정책상 run 명시 권장), `_series` 3중 복붙 |
| `plot_eff_fake_combined.py` | cross_v4 WP × {eff, fake} 한 장 | CMS 라벨 수동, `_series` 중복 |
| `plot_num_denom.py` | 효율 분자/분모 개수 vs pT | [nit] L153 WP[0] 분모 mask를 다른 WP 배열에 공유(길이 가정), 로그축 `step(where="mid")` |
| `plot_v8_overlay.py` | v8 image vs track 효율 overlay | x축 "gen A pT"가 bkg 곡선엔 부적합, 파일 없으면 예외 |
| `plot_mass_linear.py` | (짧은 레거시 질량 플롯) | — |

### 6.4 횡단 관찰
- **WP threshold 계산이 ~10곳에 흩어져 있음.** 방향("비가중 bkg, (1−WP) quantile, `>=`")은 모두 일관되지만 표본(전체 bkg / ET≥50 bkg / val split / 가중 여부)이 스크립트마다 다르고 라벨로만 구분 → 공용 `wp_threshold(score, mask, wp)` 하나로 모을 것.
- 효율 곡선 함수 3벌(`eff_curve`, `_eff_vs_et`, `eff_points`), JSON 파서 3벌, CSV `_load` 2벌, row 순서 재구성 2벌.
- binning은 전부 `[lo,hi)`로 일관, off-by-one 없음.
- Wald 오차(eff=0/1에서 0)가 `eval_gunheavy.py:84`, `make_dr_report.py:123`, `inspect_eta_eb.py:42`, 허브 L381에 공통 → Wilson/Clopper-Pearson.

---
## 7. Condor 인프라 (`condor/`, `run_holdout_fusion_pipeline.sh`)

### 7.1 공통 패턴 (모든 `condor/run_*.sh`)
- `set -eo pipefail` → LCG setup은 `set +u; source .../LCG_109_cuda/.../setup.sh; set -u`로 감쌈(올바름).
- `command -v xrdcp || exit 66`, `scratch=${_CONDOR_SCRATCH_DIR:-$PWD}`, `TMPDIR`/`HDF5_USE_FILE_LOCKING=FALSE`/`MPLCONFIGDIR`을 scratch 기준으로.
- 입력은 `xrdcp -f root://eosuser.cern.ch/... → scratch`, 출력은 `xrdcp -f -p`(`-p` = 대상 디렉터리 생성). **EOS FUSE 쓰기 안 함.**
- python 실패 → 그 rc로 종료, 부분 출력 copy-back 안 함(의도). 재시도는 `.sub max_retries` / DAG `RETRY`.
- 모든 `.sub`에 `MY.SendCredential = True` → Kerberos 전달·갱신. 장기 DAG(dc10 4.9일 9/9, remaining_eval 45/45) 성공으로 실증됨.
- [개선] `/eos/user/y/yeo/4l`과 `root://eosuser.cern.ch`가 전 스크립트에 하드코딩 → `EOS_BASE` 변수 한 곳에서 정의 권장.

### 7.2 실행 스크립트별

| 스크립트 | 역할 / 사용 .sub | 동작 | 소견 |
|---|---|---|---|
| **`run_job.sh`** | GPU 학습·eval-only 공용 래퍼. `condor_submit condor/<camp>.sub` (`queue arguments from <camp>.txt`), DAG `train_*.sub` | `--output-dir`(EOS) → 로컬 `jobout/`, `--resume-eos-dir` 자동 추가, `--compact`/`--weight-h5` scratch로 stage-in → python → 성공 시 최상위 파일을 파일별 3회 retry로 업로드(실패 `exit 65`) | [위험] fresh start 불가(§1 #9). [nit] `MPLCONFIGDIR=/tmp`, `TMPDIR`/HDF5 locking 미설정(다른 스크립트와 불일치), `--output-dir`가 마지막 인자면 unbound. eval-only job은 jobout 전체를 원래 학습 run 디렉터리로 재업로드(덮어쓰기 허용 구조) |
| **`run_eval_post.sh`** | CPU post-eval. `eval_post{,_all,_etbin,_multitask}.sub`, DAG `eval_post.sub`. 인자 `<eval_compact_dir> <campaign> <run> <multitask\|massreg>` | `EVAL_BASE` 로컬 미러 → compact/adr/npz stage-in → `make_dr_report.py`(thr 0/50, etbin) + `regen_gunheavy_eval_hmass.py`(H250/750/2000) → 업로드 | [nit] L17 detector를 run 이름 휴리스틱(`*_eb*`)으로, `$kind` 미검증, L46 업로드 retry 없음. [위험] `eval_post.sub`이 gitignore된 `.hmass_cache.json`을 transfer → fresh clone에서 hold |
| `run_gun_eval.sh` / `run_massreg_eval.sh` / `run_gunheavy_eval.sh` | GPU eval. 인자 `<cdir> <camp> <det> <noes> <run>` | compact·모델 stage-in → `eval_gunheavy.py`/`eval_massreg.py` → 업로드 | [개선] stage-out retry 없음(실패 1번에 GPU eval 전체 재실행). [확인 필요] `run_gun_eval.sh:6` 주석은 "IMAGE_TILE_SIZE는 .sub에서"인데 eval .sub에 environment 없음 → dr03(768) eval용 .sub가 아직 없음. `run_gunheavy_eval.sh`는 gunheavy_v1 고정 중복 |
| `run_gun_weights.sh` / `run_gunheavy_weights.sh` / `run_dr03_weights.sh` | `build_category_weights_gun.py` 실행 후 `weights/categories_*` 업로드 (16c/32G) | gun이 일반형, 나머지 둘은 경로 고정 | 업로드 retry 없음(전체 재실행으로 대체) |
| `run_gun_compact.sh` / `run_gunheavy_compact.sh` / `run_dr03_compact.sh` | detector별 compact 생성 | ee는 ES 때문에 메모리 큼 | [위험] `gunheavy_compact.sub`(24 GB)의 txt에 ee 줄 포함 → README 기준 64 GB 필요(별도 `gunheavy_compact_ee.sub` 있음), 재제출 시 OOM. `run_gunheavy_compact.sh`만 ee workers 8 |
| `run_gun_eval_compact.sh` / `run_gunheavy_eval_compact.sh` | 공유 20 GeV eval compact(eb, ee) | selection → eb → ee 순차 | [개선] ee 실패 시 selection·eb까지 재생성(detector별 job 분리 또는 기존 산출물 skip) |
| `run_train_build.sh` / `run_eval_build.sh` | 레거시 AOD/MiniAOD weight+compact (`build_pt100.sub`, `eval_build.sub`) | `<tier> <mode> [pt_min]` | 위와 같은 순차 재생성 문제 |
| `run_mreg_pgun_eval.sh` | mreg_v1 particle-gun eval (`mreg_pgun_eval.sub`) | | [nit] 인자 개수 검증 없음, 캠페인 하드코딩 |
| **`wait_for_file.sh`** + `dag/gate.sub` | DAG gate: DAG 밖에서 도는 학습의 `test_metrics.json`을 10분마다 `xrdfs stat`(최대 ~6.5일) | | [위험] 모든 xrdfs 실패를 "없음"으로 처리, stale 파일이면 즉시 통과 (§1 #8). [개선] 6.5일 CPU 슬롯 점유 → 학습 노드를 같은 DAG에 넣는 편이 가벼움 |
| `kerberos_test/test_eos.{sh,sub}` | SendCredential로 워커에서 EOS FUSE 쓰기가 되는지 1회성 테스트 | `condor_submit condor/kerberos_test/test_eos.sub` | 테스트라 무해 |
| `run_holdout_fusion_pipeline.sh` | 레거시 로컬 image → track → fusion 순차 실행 | `./run_holdout_fusion_pipeline.sh --detector eb --weight-h5 ... --output-root ...` | [위험] L79 기본 `./.venv/bin/python` 없음(`--python python3` 필요). 로그인 노드 장시간 GPU 작업이라 README §5와 충돌 |

### 7.3 Submit-file family (non-DAG)
공통: `universe=vanilla`, `arguments=$(arguments)`, `queue arguments from <x>.txt`, GPU는 `request_gpus=1` + `Capability>=8.0`, canary 2개 제외 `transfer_output_files=""`. txt의 스크립트가 `transfer_input_files`에 포함되는지 교차 검사 → canary 외 누락 없음.

| Family | 파일 | 자원 | retries | 비고 |
|---|---|---|---|---|
| 초기 v6 | `train_image`, `train_track`, `fusion`, `resubmit_*` | 8c/16G | 대부분 없음 | 18-way, `pipeline/make_submit.py`가 생성 |
| v7–v10 | `v7`, `v{8,9,10}_{image,track}` | 8c/16G | **없음** | 학습 옵션만 다름 |
| eval20 | `eval20_v*_{image,track}`, `eval20_cross_v{2,3,4}` | 8c/16G | cross만 3 | `--eval-only --eval-suffix _20GeV_sample` |
| cross | `cross_v1..v4`, `*_resub` | 8c/16G | 3 | `train_fusion_cross_attention.py` |
| mreg | `mreg_{image,track,cross}{,_v2..v5}` | 8c/16G | cross만 3 | mreg_v1–v5 |
| canary | `canary`, `canary_compact`, `canary_xattn` | 8c/16G | 3 | **canary·canary_compact는 stale**(아래) |
| gunheavy | `gunheavy_{weights,compact,compact_ee,eval_compact,train,lambda,eval}` | 다양 | 3 | compact ee 메모리 문제 |
| gun/dr0p2 | `gun_{weights,compact,eval_compact,eval}`, `gun_eval_dr0p2_*`, `dr0p2_{train,train_resume,mflat_train,mptflat_train}` | eval 8c/24G | 3 | |
| dr03 | `dr03_{weights,compact,train}` | compact 90G | 3 | `dr03_train.sub`만 `IMAGE_TILE_SIZE=768` |
| massreg | `massreg_dr0p2_train`, `massreg_dc_dr0p2_train{,_eb_noes,_rerun}`, `massreg_eval` | 8c/24G | 3 | `_rerun`의 "from scratch"는 EOS에 last.pt가 없다는 전제에 의존 |
| eval_post | `eval_post{,_all,_etbin,_multitask}` | 2c/12G | 2 | txt만 다름 |

- [버그(stale)] `canary.sub:7`에 `pipeline` transfer 누락 → `run_job.sh`가 항상 `--resume-eos-dir`을 붙이므로 `from pipeline import resume`에서 ModuleNotFoundError.
- [위험] `canary.sub`/`canary_compact.sub`에 `transfer_output_files=""` 없음 → 수 GB compact가 AFS 제출 디렉터리로 역전송(quota errno 122).
- [개선] v7–v10, eval20_v*, mreg image/track에 `max_retries` 없음.

### 7.4 DAG (`condor/dag/`)
사용: 레포 루트에서 `condor_submit_dag condor/dag/<name>.dag`. 노드 .sub는 `VARS arguments=... mem=... camp=...`.

| DAG | 구조 | 상태(로컬 metrics/lock) |
|---|---|---|
| `remaining_eval.dag` | 15 × (gate → eval → post) | 45/45 성공 |
| `dc10.dag` | 3 × (train_massreg → eval → post), `--dc-min-mass -10` | 9/9 성공 |
| `mptflat_pt20.dag` | weights → compact_eb/ee → train×3 → eval → post (데이터 생성 포함, 의존성 정확) | lock 있음 |
| `mflat_bcefix.dag` | 3×3, `--mass-flat-log --bce-norm wsum` | 사용자가 제거, rescue001(DONE 0개) |
| `mptflat_bcefix.dag` | 3×3, `--flat-pt-mpt --bce-norm wsum` | lock 있음 |
| `energy_norm.dag` | etot/estd/emax × 3 config + esmev(ee_es만) = 10×3 | lock 있음 |
| `disco.dag` | λ ∈ {1,10} × 3 config × 3, batch 64, `_40g.sub` | lock 있음 |

노드 템플릿: `train_multitask{,_bcefix,_mptbcefix}.sub`(로그 경로만 다른 중복 → `train_multitask_generic.sub` + `camp=`로 통합 가능), `train_multitask_generic_40g.sub`(`GlobalMemoryMb>=38000`), `train_massreg.sub`, `eval_{gun,massreg}.sub`, `eval_post.sub`, `weights_gun.sub`, `compact_gun.sub`, `gate.sub`.

- 모든 DAG가 eb/ee_es/ee_noes 3 config를 포함(esmev 예외는 타당). PARENT/CHILD 오류 없음.
- [위험] `RETRY 2` × `max_retries 3` = 최대 12회 (§1 #10). DAG에서는 `max_retries`를 빼고 `RETRY 2 UNLESS-EXIT 2` 권장.
- [위험] 새 `$(camp)`의 `condor/logs/<camp>/`를 미리 만들어야 함(`logs`는 gitignore) → 없으면 hold → DAG 정지.
- [nit] README §5에 DAG 사용법(gate, VARS 규약) 없음.

### 7.5 DAG runtime 파일 ✔
- `.gitignore`에 `condor/dag/*.dag.*` 한 줄 추가하면 `.condor.sub/.lock/.metrics/.rescueNNN/.dagman.*/.nodes.log`가 모두 처리됨(원본 `*.dag`는 매칭 안 됨).
- `condor/dag/remaining_eval.dag.condor.sub`는 생성물인데 tracked(a287c54) → `git rm --cached`. 이 파일이 있으면 재제출 시 `-f`가 필요할 수 있음(확인 필요).

---

## 8. 문서와 코드가 다른 곳
| 문서 | 서술 | 실제 |
|---|---|---|
| `docs/dataset-structure.md` Stage 2 | `*_weight_split`의 부호/크기가 train/val/test를 인코딩 | 그냥 object weight(이벤트 weight ÷ 객체 수). split은 compact 단계에서 결정 |
| `docs/PROJECT_HANDOFF.md` §5 | build_compact_dataset도 log+skip | skip 없음, 한 파일 실패로 전체 중단 |
| `README.md` §9 | eval builder에 `particle_gun_heavy` 하드코딩 | `--signal-dir` 이미 있음 |
| `README.md` §6 | 학습 시 `roc_test.png`는 unit weight | 코드는 `weight` 컬럼으로 그림(CSV weight가 실제로 1인지 확인 필요) |
| `docs/gunheavy-pipeline-code-review.md` §2.1 | stage 2가 `OBJ_PT_KEYS`(weight 파일의 obj_pt)를 사용 | stage 2는 raw에서 다시 읽음 |
| `docs/gunheavy-model-code-review.md` | image token Ni=1 | Ni=256(S=512) / 576(S=768) |
| `multitask_common.py` docstring, `--disco-lambda` help, 커밋 30645f3 | dCorr² | dCorr⁴ |

---

## 9. 권장 조치 순서

1. **보안**: `yeo.cc` untrack + `.gitignore`, GitHub repo가 public이면 history purge.
2. **진행 중/최근 결과 해석에 영향**:
   - DisCo `power=1`로 수정 → disco 캠페인 결과 해석 보류 또는 재학습. 재학습 시 batch 64 + λ=0 대조군 추가.
   - `last.pt` best_metric 저장 순서 수정(multitask 4개 파일). 지금까지 eviction/resume이 있었던 run은 `history.json`의 val_auc 최댓값 epoch와 `best_model.pt`의 epoch가 같은지 확인.
   - eval 표본 중복: 학습 compact의 test split만으로 평가하거나 (raw_file, object_idx) 교집합 제거.
   - `--bce-norm` 기본값을 `wsum`으로(또는 λ 스캔 결과를 "BCE ~1e-6" 전제로 재해석).
   - dr03: compact의 track idx 최대값 확인 → 768 grid면 `build_track_point_cloud`에 `image_size=IMAGE_TILE_SIZE` 전달 후 재학습.
3. **데이터 손실 방지**: `--eval-only`의 `unlink`를 `if args.resume_eos_dir:` 안으로, `run_job.sh`에 `--fresh`(또는 ckpt args 비교), gate에서 xrdfs 오류와 "없음" 구분.
4. **인프라 정리**: DAG retry 정책 정리, `.gitignore`(`condor/dag/*.dag.*`, `.*.sw?`), 생성물 untrack, stale canary/gunheavy_compact .sub 정리, `logs/<camp>` mkdir 절차.
5. **리포트 개선**: etbin threshold 표 저장 + 그룹별 raw quantile, `min_denom` 전달, Wilson 오차, `mass_pred_dist_signal` ylim 자동.
6. **코드 위생**: 레거시·죽은 코드를 `legacy/`로, 공용 유틸(`robust_h5_open`, `PT_BIN_EDGES`, `derive_event_mass`, `wp_threshold`)을 `pipeline/`으로 분리, gun 파이프라인 테스트 추가.
