# Alpha Creation Engine

This project will host all code related to the Alpha Creation Engine

## Bounded Alpha research with a small language model

The paper pipeline can use a small Ollama model for **hypothesis extraction**. Its
output still goes through the verified field/operator mapper, static validator,
duplicate cache, BRAIN simulator, and research gates. The local default is the
1.5B Qwen 2.5 model; the model is optional and is not run continuously. Ollama
uses two CPU threads, a 4096 token context, and unloads the model after a
request to limit local resource use.

```bash
# Install and start Ollama separately, then pull the small model once.
ollama pull qwen2.5:1.5b
python run_paper.py research/papers/example.pdf --provider ollama \
  --model qwen2.5:1.5b --slm-proposal --output research/example_dry_run.json

# Or process an existing attachment job with provider/model in its job.json.
python process_job.py research/inbox/<job-id>/job.json

# Preview a bounded follow-up search without BRAIN API calls.
python search_job.py research/inbox/<job-id>/dry_run.json --max-attempts 10
```

The search command accepts at most 50 attempts and 10 cycles. It stops on a
passing research gate, exhausted budget, quota floor, or lack of a justified
training signal. Resume by running it again on the same job; the shared cache
prevents known payloads from being simulated again. The UI also provides a
bounded live search. Live simulation requires an authenticated BRAIN session
and the existing `BRAIN_ENABLE_LIVE=1`, `--live`, and `--confirm` controls:

```bash
BRAIN_ENABLE_LIVE=1 python search_job.py research/inbox/<job-id>/dry_run.json \
  --live --confirm --max-attempts 10 --max-cycles 3
```

The Streamlit app retains its BRAIN HTTP session in server memory across page
refreshes and code reruns. A server restart or platform session expiry still
requires login again. Use **Log out of WorldQuant** to clear the retained
session when finished; do not expose the local app to other users.

For the saved Jegadeesh–Titman momentum paper, select its prepared job in the
app and click **Verify inputs and prepare Fast Expression pilot**. This reads
the current BRAIN field and operator catalog, then writes a four-candidate
dry-run. Select the new `pilot_...` job to review it. The pilot uses
`rank(ts_mean(returns, d))` at 63, 126, 189, and 252 days; `ts_mean` is an
arithmetic proxy for the paper's formation-period return and is labeled as
such in the research design. This action sends no simulations.

Passing the project's research gates means **review for submission**, not
automatic platform acceptance or compensation. The current BRAIN checks and
your consultant terms control eligibility. No command here submits an Alpha
for purchase.

### Fine-tuning on Colab

Only curated, evaluated Fast Expression examples with an Alpha ID, a passing
research gate, a training split, and traceable paper context are exported:

```bash
python export_slm_data.py --output-dir research/slm_training
```

`train_slm_colab.py` is a capped QLoRA recipe for a short lived Colab GPU. It
requires at least 100 training and 20 validation examples drawn from at least
5 and 2 distinct papers. It currently cannot run usefully because the saved
cache contains no evaluated examples. Its adapter is a training artifact;
serving it requires a compatible inference runtime and a separate validation
step before it can replace the baseline Ollama model.

Google's [Colab CLI](https://github.com/googlecolab/google-colab-cli) supports
remote T4 execution. Once the dataset threshold is met, use its `colab new
--gpu T4`, `colab upload`, `colab install`, `colab exec -f`, `colab download`,
and `colab stop` commands. Upload only the curated JSONL and training script;
keep BRAIN credentials and raw account records off the runtime. Stop the
session after downloading the adapter. The training script caps steps at 500
and defaults to 100.

```bash
colab new --gpu T4
colab upload research/slm_training/train.jsonl train.jsonl
colab upload research/slm_training/validation.jsonl validation.jsonl
colab install torch transformers datasets peft trl bitsandbytes accelerate
colab exec -f train_slm_colab.py
colab download alpha-slm-adapter.zip research/alpha-slm-adapter.zip
colab stop
```

**Installation Instructions**

We recommend using one of the following IDEs for coding and analysis in Python.
Both IDEs will install the underlying Python language requirements and the most commonly used packages along with it. For specific requirements refer to requirements.txt

Anaconda (Jupyter Notebook) -
Anaconda installs multiple IDEs including Jupyter Notebooks.
You can download Anaconda for your respective machine from https://www.anaconda.com/download#downloads

To know how to launch your first jupyter notebook, you can follow this link - https://docs.anaconda.com/free/anaconda/getting-started/hello-world/#run-python-in-a-jupyter-notebook

For a more detailed installation guide 

    Windows users - https://docs.anaconda.com/free/anaconda/install/windows/
    MacOS users - https://docs.anaconda.com/free/anaconda/install/mac-os/
    Linux users - https://docs.anaconda.com/free/anaconda/install/linux/

PyCharm -
PyCharm is another strong IDE that can help you create your machine alpha Python scripts.
A detailed installation guide - https://www.jetbrains.com/help/pycharm/installation-guide.html

    For Windows users - https://www.jetbrains.com/pycharm/download/#section=windows
    For MacOS users - https://www.jetbrains.com/pycharm/download/#section=mac
    For Linux users - https://www.jetbrains.com/pycharm/download/#section=linux

Apart from the IDEs you might need some specific packages which we have recommended in the requirements.txt file
A simple 'pip install -r requirements.txt' in the command line will install these packages for you.
