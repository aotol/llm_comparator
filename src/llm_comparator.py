import argparse
import time
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from langchain_community.llms import Ollama
from rich.console import Console
from rich.table import Table

class LLMComparator:
    def __init__(self, models: List[str], max_tokens: int = 1000, temperature: float = 0.7,
                 top_p: float = 0.9, top_k: int = 40):
        self.models = models
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.console = Console()
        self.results = {}

    def evaluate_response(self, response: str, evaluator_llm, model_name: str) -> Dict:
        """Use gpt-oss to evaluate the response with strict JSON output"""
        # Show evaluation start message
        self.console.print(f"[yellow]gpt-oss:20b is evaluating {model_name} result...[/yellow]")
        
        evaluation_prompt = f"""You are an expert evaluator. Your task is to evaluate the following plan and return ONLY a JSON object with 'score' and 'reason' fields.

        Guidelines:
        1. Score from 0-100 where:
           - 0-20: Very poor, missing crucial elements
           - 21-40: Poor, major gaps or issues
           - 41-60: Average, covers basics but lacks depth
           - 61-80: Good, well-structured with good detail
           - 81-100: Excellent, comprehensive and practical
        
        2. Consider:
           - Clarity and structure
           - Comprehensiveness
           - Practicality and feasibility
           - Level of detail

        Plan to evaluate:
        {response}

        Output your evaluation as ONLY this JSON with no other text:
        {{"score": <number 0-100>, "reason": "<your concise explanation>"}}"""
        
        eval_response = self._llm_call(evaluator_llm, evaluation_prompt)
        try:
            return json.loads(eval_response)
        except:
            return {"score": 0, "reason": "Failed to parse evaluation response"}

    def _llm_call(self, llm_obj, prompt: str) -> str:
        """Robustly call various LLM wrapper interfaces and return text.

        Supports objects that implement __call__, predict, or generate.
        """
        # Try direct call
        try:
            return llm_obj(prompt)
        except TypeError:
            # Fallbacks
            if hasattr(llm_obj, "predict"):
                return llm_obj.predict(prompt)
            if hasattr(llm_obj, "generate"):
                gen = llm_obj.generate([prompt])
                # Try common generation attributes
                try:
                    return gen.generations[0][0].text
                except Exception:
                    try:
                        return gen[0].text
                    except Exception:
                        return str(gen)
        except Exception:
            # Re-raise unexpected exceptions to be visible to the caller
            raise

    def run_comparison(self, task: str, output_file: str):
        """Run the comparison across all models"""
        results_table = Table(title="LLM Comparison Results")
        results_table.add_column("Model")
        results_table.add_column("Time (s)")
        results_table.add_column("Score")
        
        # Create evaluator LLM
        evaluator = Ollama(model="gpt-oss:20b")

        for model in self.models:
            if model == "gpt-oss:20b":  # Skip if it's the evaluator model
                continue

            self.console.print(f"\n[bold blue]Testing model: {model}[/bold blue]")
            
            # Initialize the model
            llm = Ollama(
                model=model,
                temperature=self.temperature,
                top_k=self.top_k,
                top_p=self.top_p,
                num_predict=self.max_tokens
            )

            # Time tracking
            start_time = time.time()
            
            # Run the model
            response = self._llm_call(llm, task)
            end_time = time.time()
            
            # Get evaluation
            evaluation = self.evaluate_response(response, evaluator, model)

            # Store results
            self.results[model] = {
                "response": response,
                "time": end_time - start_time,
                "score": evaluation["score"],
                "evaluation": evaluation["reason"]
            }

        # Sort results by score and add to table
        sorted_results = sorted(self.results.items(), key=lambda x: x[1]['score'], reverse=True)
        for model, result in sorted_results:
            results_table.add_row(
                model,
                f"{result['time']:.2f}",
                f"{result['score']}"
            )

        # Print table
        self.console.print(results_table)

        # Save detailed results to file
        self.save_results(output_file)

    def save_results(self, output_file: str):
        """Save detailed results to a file in Markdown format"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = Path(output_file).with_stem(f"{Path(output_file).stem}_{timestamp}")
        
        with open(output_path, 'w') as f:
            f.write("# LLM Comparison Results\n\n")
            f.write("## Summary Table\n\n")
            
            # Create markdown table header
            f.write("| Model | Time (s) | Score |\n")
            f.write("|-------|-----------|-------|\n")
            
            # Sort results by score in descending order
            sorted_results = sorted(self.results.items(), key=lambda x: x[1]['score'], reverse=True)
            
            # Add table rows
            for model, result in sorted_results:
                f.write(f"| {model} | {result['time']:.2f} | {result['score']} |\n")
            
            f.write("\n## Detailed Results\n\n")
            for model, result in sorted_results:
                f.write(f"### {model}\n\n")
                f.write("#### Performance Metrics\n")
                f.write(f"- **Time taken:** {result['time']:.2f} seconds\n")
                f.write(f"- **Score:** {result['score']}\n\n")
                f.write("#### Evaluation\n")
                f.write(f"{result['evaluation']}\n\n")
                f.write("#### Response\n")
                f.write("\n")  # Code block for response
                f.write(result['response'])
                f.write("\n\n\n")
                f.write("---\n\n")  # Horizontal rule between sections

        self.console.print(f"\n[green]Detailed results saved to: {output_path}[/green]")


def main():
    parser = argparse.ArgumentParser(description='Compare different LLM models on a planning task')
    parser.add_argument('--task', type=str, required=True, help='The task to give to the LLMs')
    parser.add_argument('--output', type=str, default='llm_comparison_results.md',
                       help='Output file path for detailed results')
    parser.add_argument('--max-tokens', type=int, default=1000,
                       help='Maximum number of tokens in the response')
    parser.add_argument('--temperature', type=float, default=0.7,
                       help='Temperature for response generation')
    parser.add_argument('--top-p', type=float, default=0.9,
                       help='Top-p value for response generation')
    parser.add_argument('--top-k', type=int, default=40,
                       help='Top-k value for response generation')

    args = parser.parse_args()

    # List of models to compare (evaluator `gpt-oss:20b` removed; qwen updated)
    models = [
        "gemma3:4b",
        "gemma3n:e2b",
        "deepseek-r1:7b",
        "llama3.2:3b",
        "qwen2.5:3b"
    ]

    comparator = LLMComparator(
        models=models,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k
    )

    comparator.run_comparison(args.task, args.output)


if __name__ == "__main__":
    main()