# Fixed dust chain with Maxwell stress

The preset in [evaluation_027.json](evaluation_027.json) reproduces the inputs to
`evaluation_027_Te_5.94293eV_n_5.504865e+13_se_1/stage_04_constant`. It uses the
eight fixed dust positions, self-consistent charges starting from the saved
stage's initial charges, 5.94293 eV electron temperature, a reference density
of 5.504865 × 10¹³ m⁻³, an axial field of 893.7132434 V/m, and 262,144
superions. The simulation runs one 5,216-step
trajectory with a 1,044-step burn-in. The plasma parameters and applied field are
held fixed for the whole run.

After [building the CUDA library](../../performance/JAX/README.md), run the
command below from the repository root. The spline derivatives require
SciPy 1.13 or later.

```bash
python examples/ChainRotationMaxwellStress/run.py --output /path/to/result \
  --maxwell --sphere-radii-um 100 150 250 \
  --sample-interval 10 --grid-points 13 --quadrature-order 20 --samples-per-block 32
```

Omitting `--maxwell` gives the usual OpenDust force calculation. With
`--background /path/to/stage_04_constant_presheath_background.npz` the example
can reuse the source calculation's presheath background. Otherwise it prepares
the background with the same settings. A small CPU integration exercise is
available with `--smoke --maxwell --output /path/to/smoke`.

## SLURM cluster

Activate the same cluster Python environment as for the chain-rotation
optimization and submit from the repository root.

```bash
export OPENDUST_PYTHON="$(command -v python)"
sbatch examples/ChainRotationMaxwellStress/slurm_maxwell_stress.sh
```

The script uses account `proj_1827`, partition `rocky`, CUDA 12.9, one GPU
and one CPU. The time limit is seven days. Output goes under
`examples/ChainRotationMaxwellStress/results/evaluation_027_<job_id>/`.
Arguments after the script path are forwarded to `run.py`, for example
`--sphere-radii-um 100 150 200 --grid-points 17` or
`--background /path/to/stage_04_constant_presheath_background.npz`.

## Potential grid and force estimates

The first sample is taken at the burn-in boundary. The default interval of
10 main steps is 0.159 ion plasma periods for the preset. In the supplied reference
history, the largest absolute lag-10 autocorrelation across all 24 Cartesian
force components was 0.042. The output includes the lag autocorrelation
measured on the new run. Use `--sample-interval` to adjust the cadence.

Each grain has its own Cartesian cube with half-width 1.15 times the largest
sphere radius. The potential is evaluated at every cube node by a blocked
Yukawa sum on the simulation device. Only the sampled steps perform this
calculation. The run accumulates a mean potential for each block. Afterward a
cubic spline gives analytic field derivatives at Gauss–Legendre polar nodes
and uniformly spaced azimuthal nodes, so surface quadrature can be refined
independently of the potential mesh. The output includes two numerical checks
on the full-window estimate: the change when every second grid point is
used and the change when the angular quadrature order is doubled. If a sphere
passes near a localized field feature, increase `--grid-points` and check
convergence on the intended radii. The optional `--potential-softening-um`
regularizes the potential sampling kernel without changing the ion dynamics.

The output contains two surface estimates. The ordinary Maxwell estimate
takes the stress of the mean field, adding the central grain's analytic
Coulomb self-field and the background. This is the DRIAD-style approximation
with the ion momentum-flux term omitted. The screened estimate uses the
cross term of the screened stress, adds the direct contribution of the
macroparticles inside each sphere, and adds the analytic-background force
from the simulation. It uses the charge-weighted ion potential, preserving
the correlation between fluctuating charge and ion field. In the zero-softening
continuum limit it recovers the matched direct orbital force. With grid
discretization or positive diagnostic softening the equality is approximate.

## Output

`structure.npz` stores all five force/charge histories, their post-burn-in
summaries, the local block potentials, and the sphere results in SI. Force
arrays for surface estimates use the axes `(grain, radius, xyz)`, prefixed
by `block` for block histories. The radius order is saved in
`maxwell_radii_m`. Numerical-check arrays begin with an additional axis
ordered as ordinary Maxwell, then screened stress.

Use `maxwell_matched_mean_direct_force_N` or
`maxwell_block_direct_force_N` to compare against the identical time
sample. The block scatter and paired standard errors use complete blocks of
equal length. The ordinary full-window estimate applies the tensor to the
full-window average potential, so it can differ from the average of the
block estimates. `structure.json` records the input settings and sample
count. The final state is saved in `structure_restart.npz`.

## Тест ошибки тангенциальной ионной силы

Из корня репозитория в том же окружении CUDA/JAX отправьте отдельную задачу.

```bash
sbatch examples/ChainRotationMaxwellStress/slurm_momentum_balance.sh
```

Скрипт читает тот же `evaluation_027.json`, готовит фон и запускает одну траекторию.
Совместимый фон можно передать через `--background /path/to/presheath_background.npz`.
По умолчанию для частицы 1 используются сферы радиусами 100, 150 и 250 мкм.
Аргументы `--particle-id`, `--sphere-radii-um` и `--block-steps` передаются в
`run.py`. Центр сферы берётся в координатах симуляции, направление касательной
строится по лабораторным координатам. Во всех оценках присутствует один и тот
же фоновый вклад на конце большого шага. Измеряется ионная сила с учётом сбора.

| Метод в CSV | Расчёт |
|---|---|
| `endpoint` | Штатная сила OpenDust в конце большого шага плюс импульс сбора за шаг. |
| `direct` | Импульс Юкавы по двум полушагам каждого сегмента интегратора плюс импульс сбора. После переинжекции второй толчок пропускается по правилу интегратора. |
| `balance` | Снаружи сферы сохраняется прямая сумма. Внутри кулоновский вклад со сбором получается из потока импульса при дрейфе, изменения запасённого импульса, столкновений и остальных быстрых сил. Добавляется поправка Юкавы. |
| `conditional` | Тот же баланс с условным средним скачком скорости при столкновении для заданных скоростей иона и выбранного нейтрала. Усредняются выбор кандидата, принятие, канал и направление рассеяния. Траектория использует фактически разыгранное столкновение. |
| `fitted` | Прямая оценка плюс коэффициент `beta`, умноженный на разность `conditional − balance`. Коэффициент минимизирует дисперсию на первой трети блоков. После пропуска одного блока отношение ошибок измеряется на оставшейся части. Требуется минимум 12 блоков. |

Баланс составляется от состояния после начального медленного толчка до состояния
перед конечным медленным толчком. Поэтому изменение импульса от медленных сил
ион–ион и фона за эти толчки исключено с обеих сторон. Удалённый при поглощении
импульс входит в оцениваемую полную ионную силу. Проверяется невязка `balance − direct`
на каждом большом шаге. Измерение добавляет работу порядка числа радиусов, умноженного
на число ионов, на каждый сегмент. Повторного расчёта пар ион–ион нет.

Результаты находятся в `results/momentum_027_<job_id>/`. В `momentum_history.npz`
записаны силы по шагам, а в `momentum_comparison.csv` — статистика после прогрева.
Для каждого радиуса смотрите `sem_ratio_to_direct` и парный бутстреп-интервал
`ratio_ci_low … ratio_ci_high`. Например, 0.7 соответствует снижению стандартной
ошибки на 30% на той же траектории. Значение для `endpoint` позволяет отдельно
оценить эффект более частой записи. Для `fitted` знаменатель использует только
проверочные блоки. Проверьте, что оценка SEM стабилизировалась при увеличении
длины блока, верхняя граница интервала ниже 1 и парная разность средних согласуется
с нулём с учётом `paired_delta_sem_N`. Интервалы предполагают примерно независимые
блоки и относятся к одному выбранному радиусу. Наиболее удачный радиус и коэффициент
стоит подтвердить на независимом seed. Время прогона с компиляцией без подготовки
фона записано как `production_wall_s` в `structure.json`. Для сравнения методов
при одинаковом бюджете GPU используйте произведение SEM² на время. Систематическое
смещение из-за веса макроиона при фиксированном числе ионов этот опыт не измеряет.

Быстрая проверка пути запуска на CPU:

```bash
python examples/ChainRotationMaxwellStress/run.py --smoke --momentum-balance --output /tmp/chain-balance-smoke
```

## Подшаговые силы для всей цепочки

Из корня репозитория в том же окружении CUDA и JAX запустите

```bash
sbatch examples/ChainRotationMaxwellStress/slurm_chain_substeps.sh
```

Для использования фона из предыдущей задачи добавьте к команде
`--background /path/to/momentum_027_4607980/presheath_background.npz`.
По умолчанию скрипт использует исходный seed и все параметры `evaluation_027.json`.
При каждом подшаге интегрируются два полутолчка Юкавы во всех трёх направлениях
для каждой пылинки с текущими координатами и зарядами. Для переинжектированного
иона правый полутолчок пропускается. За большой шаг добавляются импульс сбора
(однократно) и тот же фоновый вклад в силу, что и в штатном расчёте.

В `results/chain_substeps_027_<job_id>/chain_substep_forces.npz` находятся четыре
массива формы (основной шаг, пылинка, x/y/z) в ньютонах: `substep_ion_N`,
`endpoint_ion_N`, `substep_total_N`, `endpoint_total_N`. Они начинаются с шага 1,
до отбрасывания прогрева. Суммарная сила включает также межпылевую силу,
внешнее поле и тяжесть. Для этих вкладов используются штатные значения.
В `chain_substep_summary.csv` сохранены средние после прогрева, стандартные ошибки
и ошибка парной разности для полных блоков по 32, 64 и 128 шагов. Радиальная
и тангенциальная проекции используют лабораторную ось вращения; вертикаль
направлена вдоль оси z симуляции. Статистика в обычном `structure.npz`
соответствует штатной записи.

После скачивания результата постройте график зависимости от номера пылинки
на компьютере с Matplotlib:

```bash
python examples/ChainRotationMaxwellStress/plot_chain_substeps.py /path/to/chain_substeps_027_JOBID
```

График `chain_forces_block_64.png` показывает средние ± одну стандартную ошибку.
Размер блока можно выбрать через `--block-steps`. Для короткой CPU-проверки
используйте `run.py --smoke --chain-substeps --output /tmp/chain-smoke`
и выберите для графика блок в 2 или 4 шага.

## Проверка блочной ошибки на независимых траекториях

Из корня репозитория отправьте девять новых реализаций по две одновременно:

```bash
D=examples/ChainRotationMaxwellStress
sbatch --array=1-9%2 "$D/slurm_chain_substeps.sh"
```

В режиме массива используется фон из `$D/results/chain_substeps_027_4609009`.
Если каталог перенесён, перед отправкой задайте `OPENDUST_REFERENCE_DIR`
(абсолютный путь к папке исходного результата на кластере).
Задача с индексом i начинает расчёт с нуля с seed 739328+i. Геометрия,
начальные заряды, длительность, прогрев и сохранённый фон совпадают.
Для расширения того же ансамбля используйте следующие свободные индексы массива,
например `--array=10-19%2`; одинаковые индексы дадут повторные seed.

После успешного завершения всех девяти задач подставьте номер массива:

```bash
D=examples/ChainRotationMaxwellStress
ARRAY_ID=1234567
python "$D/compare_repeats.py" "${OPENDUST_REFERENCE_DIR:-$D/results/chain_substeps_027_4609009}" \
    "$D/results/repeats_$ARRAY_ID"/seed_* --output "$D/results/repeats_$ARRAY_ID/calibration.csv"
```

Должно быть 10 разных seed, включая исходный. Для каждой пылинки, компоненты,
типа силы и длины блока скрипт сравнивает выборочное стандартное отклонение
средних между прогонами с квадратичным средним сообщённых блочных SEM.
`sd_to_sem` около единицы соответствует ожидаемому масштабу ошибки.
Для проверки общего множителя SEM используется взвешенное среднее по прогонам
с весами 1/SEM². Интервал `scale_ci95_low … scale_ci95_high` получен из
взвешенной суммы квадратов по распределению хи-квадрат с n−1 степенями свободы.
Это приближение предполагает независимые приблизительно нормальные средние
и использует оценённые SEM как заданные. Интервалы относятся к отдельным
компонентам. Коррелированные компоненты и варианты размера блока не являются
дополнительными независимыми прогонами. Оценка относится к фиксированному фону.
