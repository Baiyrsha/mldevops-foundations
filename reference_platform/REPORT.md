# REPORT.md

## What I Built
FastAPI + ONNX Runtime (CPU EP), registry с runtime-switch, ResNet50(fp32+int8 static), YOLOv8n(fp32), Prometheus+Grafana, make bench, reference_platform/.

## Quantization
См. metrics/benchmark.csv. Критерий: (int8 p50 <= 70% fp32 p50 ИЛИ int8 size_mb <= 55% fp32 size_mb) AND accuracy drop <= 0.02 на >=300 изображений.

## Monitoring
Prometheus скрапит service:8000/metrics. Grafana: latency p50/p95, throughput, errors.

## Where It Is Weak
Упрощённый постпроцессинг YOLOv8n, прокси-accuracy в бенче, single replica, без auth/лимитов.

## Hardware constraints (16 GB)
Замерьте docker stats после старта: service+prometheus+grafana + модели ~400-700MB, с headroom < 16GB.
