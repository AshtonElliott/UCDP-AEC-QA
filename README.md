# UCDP-AEC-QA
This is the documentation of additional QA done on the UCDP-AEC Dataset found here:
https://github.com/ltgoslo/ucdp-aec

## JSON Conversion
The JSONL files above are the UCDP-AEC Dataset that was converted from their id form. The details and how-to can be found on the original repository.

We have two versions of the conversion script:
  1. Conversion.py
  2. Conversion&Max1000.py

The only difference is the number of converted articles (there are roughly 10000 articles in total).

When using the JSON Convertor, you must change the filepath to where the jsonl file is currently located.

Ex:
```bash
  script_dir = os.path.dirname(os.path.abspath(__file__))
```

Once in JSON format, you can annotate them however you please manually. For us, we utilized Label Studio:
https://labelstud.io/

---
## Manual Annotation
The manual Annoation can be done any way you prefer. For us, it was using Label Studio. Should you also choose to use Label Studio, it is worth noting that the JSON exported will be condensed to one line. To ease the viewing process, we created a script, Format_Restorer.py, that creates a new json that holds the exported json's data in the non-one line format and only requires the change of two parts:
- The source directory to your exported JSON file (Line 5):
```bash
  unformatted_file = os.path.join(script_dir, 'Temp_APSA.json')
```
- The result directory and name to your new formatted JSON file (Line 6):
```bash
  formatted_file = os.path.join(script_dir, 'Annotated_APSA.json')
```

---
## Local LLM Annotation

Use the [shared LLM runner](llm/README.md) to run predictions with Ollama and
evaluate the saved results.

---

## HPC LLM Annotation

On HPC, start Ollama on the allocated node and run the shared LLM runner in a second terminal.

### Ollama CLI Installation and serving on Terminal 1

```bash
# Enter the project folder
cd <YOUR_PROJECT_DIR>

# Download the Ollama Linux archive
curl -fL https://ollama.com/download/ollama-linux-amd64.tar.zst -o ollama.tar.zst

# Create a user-local install folder and extract Ollama there
mkdir -p ~/.local
tar -I zstd -xf ollama.tar.zst -C ~/.local

# Everything above is only needed to be done the first time. For repeats, start at the srun command below.

# allocate for resources (This is dependent on your HPC).
srun -p h100 --mem=32GB --time=01:00:00 --gres=gpu:1 --pty /bin/bash

# Load Ollama from your user install and store models in the project folder. 
# MAKE SURE THE MODEL WEIGHTS FILES ARE STORED IN A FOLDER THAT DOES NOT HAVE TOO MUCH LIMITS ON THE SIZE.
export PATH="$HOME/.local/bin:$PATH"
export OLLAMA_MODELS="<YOUR_PROJECT_DIR>/ollama_models"

# Check Ollama and start the server
ollama --version
ollama serve
```

### Run predictions in terminal 2

Connect to the allocated node, enter the repository, and make sure the selected
model is available on the running Ollama server. Follow the
[LLM runner instructions](llm/README.md) for the prediction commands.

### Checking status in terminal 3 (Optional)

```bash
nvidia-smi
ps aux | grep ollama
ps aux | grep python
watch -n 2 nvidia-smi
```
**OR:**

```bash
ml jobstats
jobstats <JOB_ID>
```

---

## Notes
*<Node_Name> is the Node that is being used. For example, if I used squeue --me and got the following below, the <Node_Name> would be g-04-02:
```bash
               JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)
            218313      h100     bash aee23000  R       9:18      1 g-04-02
```

---
