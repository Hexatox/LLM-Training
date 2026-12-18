# Students
- Malki Adnane   
- Sellami Ahmed Yassine
# MBPP Python Function Generator (GRPO)

This project fine-tunes `Qwen/Qwen2.5-0.5B-Instruct` with LoRA and GRPO on the official MBPP programming split. The reward is the fraction of supplied unit tests passed; generated code is evaluated in a time-limited subprocess. The app uses the locally trained model and no paid model API.

## Results

The official split sizes are train 374, validation 90, and test 500. The notebook evaluates base and selected models on the held-out test split.

| Model | Test mean reward | Test pass@1 |
| --- | ---: | ---: |
| Base (before RL) | 0.2340 | 0.1980 |
| GRPO (after RL) | 0.2587 | 0.2180 |

The selected setup improved test mean reward by 0.0247 and pass@1 by 0.0200. Two 10-step runs changed only learning rate: 5e-5 scored validation mean reward 0.2333 (pass@1 0.2111), while 1e-4 scored 0.1593 (pass@1 0.1333). The 5e-5 run was selected. These are short local runs intended to complete on the available 8 GB GPU; increase `max_steps` for a longer training run.

## Test examples

The following are examples from the selected model's 500-task test evaluation, including partial and failed cases.

1. **PASS (1.00)** — Remove the first and last occurrence of a character from a string (`remove_Occ`). The generated function removes matching characters and passed all three supplied assertions.

   ```python
   def remove_Occ(s, ch):
       s = s.replace(ch, '')
       return s.replace(ch, '')
   ```

2. **PASS (1.00)** — Find the perimeter of a square (`square_perimeter`). It returned `4 * side` and passed all three assertions.

   ```python
   def square_perimeter(a):
       return 4 * a
   ```

3. **PASS (1.00)** — Remove from the first string all characters also present in the second string (`remove_dirty_chars`). It used set membership and passed all three assertions.

   ```python
   def remove_dirty_chars(string, second_string):
       set2 = set(second_string)
       return ''.join(char for char in string if char not in set2)
   ```

4. **PARTIAL (0.67)** — Check whether a number is a Woodall number (`is_woodall`). The generated divisibility rule passed two of three assertions.

   ```python
   def is_woodall(x):
       return x % 3 == 0 and x % 5 == 0
   ```

5. **FAIL (0.00)** — Sort a matrix by the sum of each row (`sort_matrix`). The generated code sorted values within rows and transposed them, so it failed all supplied assertions.

   ```python
   def sort_matrix(M):
       sorted_rows = [sorted(row) for row in M]
       return list(zip(*sorted_rows))
   ```

## Run the notebook

Start Docker with `docker compose up --build -d`. Open [Jupyter](http://127.0.0.1:8888/) and run `notebooks/MALKI_Adnane_GenAiTp04.ipynb`. It saves the merged model under `notebooks/final_model/`, the experiment log to `notebooks/experiments_log.csv`, and the reward plot to `notebooks/reward_curve.png`.

To publish model weights, set `HF_TOKEN` and optionally `HF_REPO_ID` in the container environment before running the notebook. Without a token, training and local deployment work and the Hub upload is skipped.

## Run the app

After training, start the Streamlit service with `docker compose --profile app up -d app`. Open the [local app](http://127.0.0.1:8501/). It loads `./notebooks/final_model` by default; set `MODEL_ID` if you uploaded the model to the Hub. Optional unit-test execution runs generated Python locally, so only run code and tests you trust.

## Files

- `notebooks/MALKI_Adnane_GenAiTp04.ipynb` — data splits, reward function, experiment comparison, reward curve, test metrics and examples, and app source.
- `app.py` — Streamlit deployment app.
- `requirements.txt` — Python dependencies.
- `docker-compose.yml` — Jupyter and Streamlit services.

The model checkpoint and app are prepared locally. Publishing to Hugging Face and pushing to a public GitHub repository still require the account credentials and repository target. A one-minute demo video remains to be recorded from the running app.
