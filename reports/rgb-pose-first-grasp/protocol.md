# Парный тест оценки поз кубиков для первого захвата

На каждой из 64 раскладок дважды сбрасываем сцену к одному seed. В первом прогоне скрипт получает точные центры и ориентации всех четырёх кубиков. Во втором он получает четыре позы от готовой сети `DenseCubePoseEncoder`, которая видит один кадр 144×144 с каждой из камер `overhead` и `oblique` и шесть измеренных углов суставов. Веса и нормализация берутся из архивного `bundle/actors/q`. [Оценочные seed](../act-joint-history/test-roster.json)

В обоих прогонах скрипт выбирает кубик с минимальным X, строит верхний захват и проверяет столкновения в отдельной копии сцены с поданными позами. Затем он выполняет одну попытку в основной сцене и выдерживает десять дополнительных тактов с последней командой. Состояние кубиков основной сцены в ветке с камерами используется при расчёте метрик.

Успех засчитывается, если центр одного кубика продержался выше 60 мм с контактом губки десять тактов подряд в пределах первых 240 тактов при 20 Гц. Дополнительно считаем, сколько раз поднят выбранный кубик и сколько раз поднят первый кубик по точному порядку. Сопоставляем предсказанные и точные позы по минимуму суммарных расстояний между центрами. Измеряем ошибку центров по XY и XYZ и угол между предсказанной и точной ориентацией с учётом маркировки граней.

## Воспроизведение

Прогон выполнен на CPU с Python 3.12.3, MuJoCo 3.17.0 и PyTorch 2.8.0. SHA-256 архивных весов `actors/q/model.safetensors` — `21c3c190a99fe017c077d6f44bb87fe4484e808336d11b5294c9a9461e998a57`. Скрипт записи кадров снимает начальные раскладки в текущей сцене. Скрипт инференса загружает реализацию модели из архива и сверяет калибровки камер и формат входа.

```bash
out=outputs/rgb-pose-first-grasp
archive=outputs/runpod-act-20261122/relay/so101-diamond-2-incumbent-100-of-240/so101-diamond-2-incumbent-100-of-240.tar
bundle=independent-incumbent-100-240/bundle
roster=reports/act-joint-history/test-roster.json
mkdir -p "$out/input"
tar -xf "$archive" -C "$out/input" "$bundle/actors/q" "$bundle/source/src/so101_diamond"

export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ATEN_CPU_CAPABILITY=default DNNL_MAX_CPU_ISA=AVX
PYTHONPATH="$PWD/src" python experiments/rgb_pose_first_grasp.py capture "$roster" "$out/frames.npz"
PYTHONPATH="$out/input/$bundle/source/src" python experiments/predict_archived_cube_poses.py \
  "$out/input/$bundle/actors/q" "$out/frames.npz" "$out/predictions.npz"
PYTHONPATH="$PWD/src" python experiments/rgb_pose_first_grasp.py evaluate \
  "$roster" "$out/predictions.npz" reports/rgb-pose-first-grasp/results.json
```
