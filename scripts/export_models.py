import os
import argparse
from huggingface_hub import HfApi, create_repo, upload_folder


def parse_args():
	p = argparse.ArgumentParser()
	p.add_argument("--model_dir", required=True)
	p.add_argument("--repo_id", required=True, help="e.g., username/NeuroDetectText-v1")
	p.add_argument("--private", action="store_true")
	p.add_argument("--token", default=os.getenv("HF_TOKEN", ""))
	return p.parse_args()


def main():
	args = parse_args()
	api = HfApi()
	create_repo(args.repo_id, private=args.private, exist_ok=True, token=args.token)
	upload_folder(repo_id=args.repo_id, folder_path=args.model_dir, repo_type="model", token=args.token)
	print(f"Uploaded {args.model_dir} to {args.repo_id}")


if __name__ == "__main__":
	main()
