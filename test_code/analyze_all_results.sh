#!/bin/bash
# analyze_all_results.sh

echo "=========================================="
echo " ANALYZING ALL RESULTS"
echo "=========================================="

RESULT_DIR="./results_20251015"

# GPT 분석
echo ""
echo "[1/2] Analyzing GPT results..."
echo "------------------------------------------"
python analyze_gpt_results.py

# Gemini Class 분석
echo ""
echo "[2/2] Analyzing Gemini Class results..."
echo "------------------------------------------"
python analyze_gemini_class_results.py

echo ""
echo "=========================================="
echo " ANALYSIS COMPLETE"
echo "=========================================="
echo ""
echo "Results saved in:"
echo "  • GPT: ${RESULT_DIR}/fake_toy_gpt/"
echo "  • Gemini Class: ${RESULT_DIR}/fake_toy_gemini_class/"