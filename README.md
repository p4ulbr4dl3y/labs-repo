# Лабораторные работы

Выполненные лабораторные работы по машинному обучению. Каждая лаборатория содержит исполненный ноутбук, его markdown-версию с ячейками, кодом, выводами и картинками отдельными файлами, а также артефакты результатов.

## Содержание

- [lab2-yolo-quantization](lab2-yolo-quantization/) — квантование YOLOv10: FP32, FP16 и INT8 в ONNX Runtime на CPU, сравнение размера, скорости и mAP. Markdown: [lab2.md](lab2-yolo-quantization/lab2.md).
- [lab5-lora-dino](lab5-lora-dino/) — LoRA (r=8) поверх DINOv2 ViT-S/14 на TinyImageNet-200, сравнение с линейным пробником на замороженных признаках. Markdown: [lab5.md](lab5-lora-dino/lab5.md).
- [lr1-uplift](lr1-uplift/) — uplift-моделирование на Lenta и X5 RetailHero: ClassTransformation, TwoModels, SoloModel и uplift-метрики. Markdown: [lr1_uplift.md](lr1-uplift/lr1_uplift.md).
- [lr-rl](lr-rl/) — глубокое обучение с подкреплением: DQN, REINFORCE и Actor-Critic на Gymnasium, собственная реализация PPO для LunarLander, сравнение архитектур PolicyNetwork. Markdown: [lr_rl.md](lr-rl/lr_rl.md).
- [lr2-recsys](lr2-recsys/) — рекомендательные системы на MovieLens ml-latest-small: разреженная матрица user-item, валидация по времени с фолдами test_dates, бейзлайны, Implicit ALS и матричная факторизация SGD, стабильность метрик во времени. Markdown: [lr2_recsys.md](lr2-recsys/lr2_recsys.md).
- [lr3-pruning](lr3-pruning/) — структурное сжатие на Fashion-MNIST: неструктурированное и структурированное прореживание, дистилляция знаний, низкоранговая SVD-факторизация. Markdown: [lr3_pruning.md](lr3-pruning/lr3_pruning.md).

## Примечания

- Данные в репозиторий не включены (см. .gitignore), ноутбуки скачивают или читают их локально по путям, указанным в коде.
- Картинки из ноутбуков в markdown лежат отдельными файлами в каталогах `*_files/` рядом с md-файлами и подключены относительными ссылками.
