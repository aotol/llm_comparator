# LLM Comparator

A Python tool to compare different LLM models' performance on planning tasks using Langchain and Ollama.

## Prerequisites

- Python 3.8+
- Ollama installed with the following models:
  - gemma3:4b
  - deepseek-r1:7b
  - llama3.2:3b
  - gemma3n:e2b
  - gpt-oss:20b
  - qwen3:4b

## Installation

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows, use: venv\Scripts\activate
```

2. Install the required packages:
```bash
pip install -r requirements.txt
```

## Usage

Run the comparator with a specific task:

```bash
python src/llm_comparator.py --task "Plan a birthday party for a 10-year-old child"
```

Optional arguments:
- `--output`: Specify output file path (default: llm_comparison_results.txt)
- `--max-tokens`: Maximum tokens in response (default: 1000)
- `--temperature`: Temperature for generation (default: 0.7)
- `--top-p`: Top-p value (default: 0.9)
- `--top-k`: Top-k value (default: 40)

Example with all options:
```bash
python src/llm_comparator.py \
    --task "Plan a birthday party for a 10-year-old child" \
    --output "party_planning_comparison.txt" \
    --max-tokens 2000 \
    --temperature 0.8 \
    --top-p 0.95 \
    --top-k 50
```

## Output

The tool will:
1. Run the planning task through each LLM model
2. Measure execution time and memory usage
3. Use gpt-oss:20b to evaluate each response
4. Display a comparison table in the console
5. Save detailed results to a file