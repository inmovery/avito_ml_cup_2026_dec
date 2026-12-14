# Документация

## Основные документы

1. [Задача и данные](task_and_data.md)
2. [Подход](approach.md)
3. [Валидация](validation.md)
4. [Эксперименты](experiments.md)
5. [Результаты](results.md) и [таблица всех прогонов стенда](results/sigsearch_runs.md)
6. [Воспроизведение](reproduce.md)
7. [Уроки](lessons.md)

Основные документы написаны после остановки проекта. Если журнал или план им противоречит, верны они.

## Журналы

Записаны по ходу работы, содержат подробности и промежуточные цифры.

| Файл | Содержание |
|---|---|
| [sigsearch_scratch1_runs.md](logs/sigsearch_scratch1_runs.md) | главный журнал: волны 0–8 стенда, разбор каждого прогона |
| [sigsearch_feature_sets_catalog.md](logs/sigsearch_feature_sets_catalog.md) | состав каждого набора признаков, колонка за колонкой |
| [sigsearch_summary.md](logs/sigsearch_summary.md) | первый запуск стенда |
| [w0_forensics_log.md](logs/w0_forensics_log.md) | разведка данных |
| [tA](logs/tA_log.md), [tB](logs/tB_log.md), [tC](logs/tC_log.md), [tD](logs/tD_log.md), [tE](logs/tE_log.md) | журналы моделей волны 1 |
| [tC_audit_and_w1_status.md](logs/tC_audit_and_w1_status.md) | разбор ошибок T-C: длинные ленты, чекпойнты, TTA |
| [w3u_unlocked_checks.md](logs/w3u_unlocked_checks.md) | проверки на утечки |
| [old_rebuild_prandom_a3.md](logs/old_rebuild_prandom_a3.md) | пересборка детектора «случайных» лент |
| [runcrate_harness/](logs/runcrate_harness/) | сырые логи стенда, из них собраны таблицы |

## Задания треков

Что планировалось построить в каждом модуле: [подготовка данных](tracks/w0_foundation.md), [разведка](tracks/w0_data_forensics.md), [T-A](tracks/tA_fresh_lf.md), [T-B](tracks/tB_e2e_trans.md), [T-C](tracks/tC_hstu_ranker.md), [T-D](tracks/tD_gbdt_full.md), [T-E](tracks/tE_pretrain.md), [T-B и T-C по открытому рецепту](tracks/tC_tB_oldrecipe.md), [финальный ансамбль](tracks/final_ensemble.md).

## Архив планов

Папка [plans/](plans/) хранит планы в том виде, в каком они писались. Сроки, стоимость и ожидаемые приросты в них не сбылись или не проверялись. Последним действовал [plan_v2_revised.md](plans/plan_v2_revised.md), его состояние на момент остановки записано в [plan_status.md](plans/plan_status.md). Прогнозы по сигналам, сделанные до прогонов: [signal_sets_predictions.md](plans/signal_sets_predictions.md).

## Словарь

| Термин | Значение |
|---|---|
| лента | одна выдача: пользователь и от 5 до 300 кандидатов |
| открытый рецепт, «старый рецепт», `oldrecipe` | решение [hivaze/avito-personal-ranking-2026](https://github.com/hivaze/avito-personal-ranking-2026) |
| старый проект, `avito_cup_new` | предыдущий проект на том же соревновании: воспроизведение открытого рецепта со своей обвязкой. Кода в этом репозитории нет |
| якорь, `s8_m2_fdxB_l04` | ансамбль старого проекта, val 0.40225, Public 0.39565 |
| база v2 | 134 признака, с которыми сравнивались все наборы на стенде |
| Δ | изменение NDCG относительно базы на тех же лентах |
| z, z′ | значимость без учёта и с учётом шума обучения |
| hold | ленты train, не попавшие в обучение |
| `prandom` | оценка вероятности, что лента train показана в случайном порядке |
| ранний и поздний val | 7 543 ленты за 22–23 сентября и 6 880 лент за 24–25 сентября |
| холодные ленты | срез W4: ленты, где не меньше половины объявлений не встречалось в train |
| KD | дистилляция: студент учится повторять оценки учителя |
