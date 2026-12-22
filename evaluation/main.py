import argparse
import io
import re
import sys
from pathlib import Path

from scripts.timings import RUNTIME_HEADING, runtime_section, timed, timed_run



BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / 'data' / 'evaluation_results'

def split_runtime(report):
    before, heading, after = report.partition(f"\n{RUNTIME_HEADING}\n")
    if not heading:
        return report, ""
    boundary = re.search(r"(?m)^(?:#{1,6} |---$)", after)
    if boundary:
        return before.rstrip() + "\n\n" + after[boundary.start():], RUNTIME_HEADING + "\n" + after[:boundary.start()]
    return before.rstrip() + "\n", RUNTIME_HEADING + "\n" + after


def insert_runtime(report, runtime):
    if not runtime:
        return report
    from scripts.report_generator import report_tables

    lines, tables = report_tables(report)
    end = max((end for heading, (_, end, _) in tables.items() if "Leaderboard" in heading),
              default=len(lines))
    before = "\n".join(lines[:end]).rstrip()
    after = "\n".join(lines[end:]).lstrip("\n")
    result = before + "\n\n" + runtime.rstrip() + "\n"
    return result + "\n" + after + "\n" if after else result


class MarkdownLogger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log_file = Path(filename)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        
        previous = self.log_file.read_text(encoding='utf-8') if self.log_file.exists() else ''
        self.previous_report, _ = split_runtime(previous)
        self.output = io.StringIO()

    def write(self, message):
        self.terminal.write(message)
        self.output.write(message)

    def save(self):
        from scripts.report_generator import merge_report
        result = merge_report(self.previous_report, self.output.getvalue())
        result = insert_runtime(result, runtime_section())
        temporary = self.log_file.with_suffix('.md.tmp')
        try:
            temporary.write_text(result, encoding='utf-8')
            temporary.replace(self.log_file)
        finally:
            temporary.unlink(missing_ok=True)

    def flush(self):
        self.terminal.flush()

def main():
    parser = argparse.ArgumentParser(description="Master pipeline for LLM Evaluation")
    
    parser.add_argument('--correlation', action='store_true', help='Run calculate_correlation.py')
    parser.add_argument('--iaa', action='store_true', help='Run calculate_iaa.py')
    parser.add_argument('--semantic', action='store_true', help='Run semantic_diagnostic.py')
    parser.add_argument('--pipeline', action='store_true', help='Run compute evaluation (saves JSON artifact)')
    parser.add_argument('--report', action='store_true', help='Generate markdown and visuals from saved JSON artifact')
    parser.add_argument('--all', action='store_true', help='Run all compute and reporting pipelines')
    parser.add_argument('--q', type=int, default=None, help='Filter pipeline to a specific question (e.g. 1 or 2)')
    parser.add_argument('--bert', action='store_true', help='Filter to BERT and ConfliBERT models only')
    parser.add_argument('--generative', '--llm', dest='generative', action='store_true', help='Filter to Generative LLMs only')

    parser.add_argument('--prediction-file', action='append', help='Score only this prediction filename (repeatable)')
    args = parser.parse_args()
    if args.prediction_file and not (args.pipeline or args.all):
        parser.error('--prediction-file requires --pipeline')

    if not any([args.correlation, args.iaa, args.semantic, args.pipeline, args.report, args.all]):
        parser.print_help()
        return

    if args.bert and args.generative:
        print("[Notice] Both --bert and --generative flags provided. Defaulting to all models combined.", file=sys.stderr)
        mode = "all"
    elif args.bert:
        mode = "bert"
    elif args.generative:
        mode = "generative"
    else:
        mode = "all"

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = BASE_DIR / "evaluation_report.md"
    
    if args.iaa or args.all:
        from scripts.calculate_iaa import calculate_iaa
        calculate_iaa()

    if args.correlation or args.all:
        from scripts.calculate_correlation import run_correlation_pipeline
        run_correlation_pipeline()
        
    if args.pipeline or args.all:
        from scripts.run_eval import run_evaluation_pipeline
        options = {'question_filter': args.q, 'model_filter': mode}
        if args.prediction_file:
            options['prediction_files'] = args.prediction_file
        with timed("evaluation", workflow=mode, question=args.q or ""):
            run_evaluation_pipeline(**options)

    if args.semantic or args.all:
        from scripts.semantic_diagnostic import run_comprehensive_evaluation
        run_comprehensive_evaluation()

    if args.report or args.all:
        with timed("report", workflow=mode):
            logger = MarkdownLogger(report_path)
            sys.stdout = logger
            try:
                from scripts.report_generator import generate_full_report
                generate_full_report(previous_report=logger.previous_report)
            finally:
                sys.stdout = logger.terminal
            logger.save()
        print(f"\n[Run complete. Output saved directly to {report_path}]")



if __name__ == "__main__":
    main()