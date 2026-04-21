# Bank Subset Readable Diagnosis Report

This file summarizes the final HybridRCA-Agent predictions for the selected OpenRCA Bank subset.

## Case 0001_task_6

- Expected component: Redis02
- Predicted component: Redis02
- Expected reason: high memory usage
- Predicted reason: high memory usage
- Top-3 ranked components: Redis02 | IG01 | IG02
- Diagnosis summary: The most likely root cause component is Redis02. The detected reason is high memory usage. This conclusion is supported by 5 telemetry evidence items selected from the filtered incident window.
- Recommended action: Inspect Redis02 memory usage, OOM events, container limits, and recent deployment changes.

## Case 0002_task_6

- Expected component: Tomcat01
- Predicted component: Tomcat03
- Expected reason: high memory usage
- Predicted reason: high memory usage
- Top-3 ranked components: Tomcat03 | Tomcat01 | ServiceTest1
- Diagnosis summary: The most likely root cause component is Tomcat03. The detected reason is high memory usage. This conclusion is supported by 5 telemetry evidence items selected from the filtered incident window.
- Recommended action: Inspect Tomcat03 memory usage, OOM events, container limits, and recent deployment changes.

## Case 0004_task_6

- Expected component: Tomcat04
- Predicted component: dockerA2
- Expected reason: network latency
- Predicted reason: network latency
- Top-3 ranked components: dockerA2 | dockerB2 | Tomcat04
- Diagnosis summary: The most likely root cause component is dockerA2. The detected reason is network latency. This conclusion is supported by 5 telemetry evidence items selected from the filtered incident window.
- Recommended action: Inspect dockerA2 for slow dependencies, thread saturation, retry storms, and timeout settings.

## Case 0006_task_7

- Expected component: apache02
- Predicted component: apache02
- Expected reason: network packet loss
- Predicted reason: network packet loss
- Top-3 ranked components: apache02 | ServiceTest7 | ServiceTest5
- Diagnosis summary: The most likely root cause component is apache02. The detected reason is network packet loss. This conclusion is supported by 0 telemetry evidence items selected from the filtered incident window.
- Recommended action: Inspect apache02 network paths, DNS/service discovery, firewall rules, and upstream availability.

## Case 0008_task_7

- Expected component: MG01
- Predicted component: MG01
- Expected reason: network latency
- Predicted reason: network latency
- Top-3 ranked components: MG01 | ServiceTest10 | ServiceTest9
- Diagnosis summary: The most likely root cause component is MG01. The detected reason is network latency. This conclusion is supported by 5 telemetry evidence items selected from the filtered incident window.
- Recommended action: Inspect MG01 for slow dependencies, thread saturation, retry storms, and timeout settings.

## Case 0009_task_6

- Expected component: MG02
- Predicted component: MG02
- Expected reason: network packet loss
- Predicted reason: network packet loss
- Top-3 ranked components: MG02 | apache02 | Tomcat04
- Diagnosis summary: The most likely root cause component is MG02. The detected reason is network packet loss. This conclusion is supported by 5 telemetry evidence items selected from the filtered incident window.
- Recommended action: Inspect MG02 network paths, DNS/service discovery, firewall rules, and upstream availability.

## Case 0017_task_6

- Expected component: Tomcat01
- Predicted component: Tomcat01
- Expected reason: network latency
- Predicted reason: network latency
- Top-3 ranked components: Tomcat01 | IG01 | IG02
- Diagnosis summary: The most likely root cause component is Tomcat01. The detected reason is network latency. This conclusion is supported by 5 telemetry evidence items selected from the filtered incident window.
- Recommended action: Inspect Tomcat01 for slow dependencies, thread saturation, retry storms, and timeout settings.

## Case 0018_task_6

- Expected component: MG02
- Predicted component: ServiceTest4
- Expected reason: network packet loss
- Predicted reason: network packet loss
- Top-3 ranked components: ServiceTest4 | apache02 | ServiceTest6
- Diagnosis summary: The most likely root cause component is ServiceTest4. The detected reason is network packet loss. This conclusion is supported by 5 telemetry evidence items selected from the filtered incident window.
- Recommended action: Inspect ServiceTest4 network paths, DNS/service discovery, firewall rules, and upstream availability.

## Case 0023_task_7

- Expected component: apache01
- Predicted component: apache01
- Expected reason: network packet loss
- Predicted reason: network latency
- Top-3 ranked components: apache01 | Tomcat03 | ServiceTest1
- Diagnosis summary: The most likely root cause component is apache01. The detected reason is network latency. This conclusion is supported by 0 telemetry evidence items selected from the filtered incident window.
- Recommended action: Inspect apache01 for slow dependencies, thread saturation, retry storms, and timeout settings.

## Case 0024_task_6

- Expected component: apache01
- Predicted component: ServiceTest4
- Expected reason: network latency
- Predicted reason: network packet loss
- Top-3 ranked components: ServiceTest4 | ServiceTest1 | ServiceTest10
- Diagnosis summary: The most likely root cause component is ServiceTest4. The detected reason is network packet loss. This conclusion is supported by 5 telemetry evidence items selected from the filtered incident window.
- Recommended action: Inspect ServiceTest4 network paths, DNS/service discovery, firewall rules, and upstream availability.
