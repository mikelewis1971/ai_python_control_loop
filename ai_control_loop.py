import requests
import sys
import json
import re
import os


class LMStudioClient:
    """
    A robust client wrapper for LM Studio's native v1 REST API.
    Handles dual-model orchestration: a Worker model for execution and an Evaluator model 
    for dynamic prompt optimization and output validation.
    """

    def __init__(self, api_token="hidden", base_url="http://localhost:31415"):
        self.api_token = api_token
        self.base_url = base_url.rstrip('/')
        self.chat_url = f"{self.base_url}/api/v1/chat"

    def _get_headers(self):
        return {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json"
        }

    def raw_chat_request(self, target_model, prompt, system_prompt="You are a helpful assistant.", temperature=0.0,
                         integrations=None):
        """Submits raw POST request to LM Studio API, targeting a specific model ID."""
        payload = {
            "model": target_model,
            "system_prompt": system_prompt,
            "input": prompt,
            "temperature": temperature
        }
        if integrations is not None:
            payload["integrations"] = integrations

        try:
            response = requests.post(self.chat_url, headers=self._get_headers(), json=payload, timeout=180)
            return response
        except requests.exceptions.ConnectionError:
            print(f"[ERROR] Connection failed. Is LM Studio running on {self.base_url}?")
            sys.exit(1)

    def extract_worker_execution(self, response_json):
        """
        Parses output to return text, raw tool logs, AND dynamically discovers 
        any file paths the Worker attempted to manipulate.
        """
        outputs = response_json.get("output", [])
        messages = []
        tool_events = []
        discovered_paths = set()

        for item in outputs:
            item_type = item.get("type")

            if item_type == "tool_call":
                tool_name = item.get("tool", "unknown_tool")
                args = item.get("arguments", {})
                tool_output = item.get("output", "No output returned.")

                # Dynamically hunt for file paths in the tool arguments
                for key in ["path", "file_path", "filename", "file", "destination"]:
                    if key in args and isinstance(args[key], str):
                        # Filter out basic python commands or non-paths if they slip in
                        if "/" in args[key] or "\\" in args[key] or args[key].endswith(('.py', '.md', '.txt', '.json')):
                            discovered_paths.add(args[key])

                log_entry = (
                    f"Tool Executed: {tool_name}\n"
                    f"Arguments: {json.dumps(args, indent=2)}\n"
                    f"Result/Terminal Output:\n{tool_output}\n"
                    f"{'=' * 40}"
                )
                tool_events.append(log_entry)

            elif item_type == "message":
                content = item.get("content", "")
                if content.strip():
                    messages.append(content)

        worker_output = "".join(messages).strip()
        tool_logs = "\n\n".join(tool_events).strip() if tool_events else "No tools were executed."

        return worker_output, tool_logs, list(discovered_paths)

    def parse_evaluator_json(self, raw_response_text):
        """Regex-based JSON parser to extract the structured evaluation."""
        json_match = re.search(r"```json\s*(\{.*?\})\s*```", raw_response_text, re.DOTALL | re.IGNORECASE)
        if not json_match:
            json_match = re.search(r"```\s*(\{.*?\})\s*```", raw_response_text, re.DOTALL)

        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        try:
            return json.loads(raw_response_text.strip())
        except json.JSONDecodeError:
            pass

        brace_match = re.search(r"(\{.*\})", raw_response_text, re.DOTALL)
        if brace_match:
            try:
                return json.loads(brace_match.group(1))
            except json.JSONDecodeError:
                pass

        return {
            "status": "FAIL",
            "reasoning": f"Evaluator failed to output valid JSON. Raw text received: {raw_response_text}",
            "revised_prompt": "Please re-attempt the task while strictly adhering to instructions and correct tool execution."
        }

    def verify_discovered_files(self, paths):
        """
        Physically queries the local filesystem for dynamically discovered paths.
        """
        if not paths:
            return "No files were dynamically discovered in the tool execution logs."

        verification_reports = []
        for file_path in paths:
            normalized_path = file_path.replace('\\', '/')

            if os.path.exists(normalized_path):
                try:
                    with open(normalized_path, 'r', encoding='utf-8', errors='ignore') as f:
                        live_content = f.read()

                    file_size = os.path.getsize(normalized_path)

                    report_item = (
                        f"Discovered File: {normalized_path}\n"
                        f"Status: [EXISTS ON DISK]\n"
                        f"File Size: {file_size} bytes\n"
                        f"Actual Content:\n---\n{live_content}\n---"
                    )
                except Exception as e:
                    report_item = f"Discovered File: {normalized_path}\nStatus: [EXISTS] but read failed. Error: {str(e)}"
            else:
                report_item = (
                    f"Discovered File: {normalized_path}\n"
                    f"Status: [ABSENT - FILE NOT FOUND!]\n"
                    f"Warning: The Worker claimed to interact with this path, but it does not physically exist."
                )

            verification_reports.append(report_item)

        return "\n\n".join(verification_reports)

    def cleanup_files(self, paths):
        """Physically deletes discovered output files to guarantee a clean slate."""
        if not paths:
            return

        print("🧹 Cleaning slate: Deleting dynamically discovered outputs from previous run...")
        for file_path in paths:
            normalized_path = file_path.replace('\\', '/')
            if os.path.exists(normalized_path):
                try:
                    os.remove(normalized_path)
                    print(f" -> Deleted: {normalized_path}")
                except Exception as e:
                    print(f" -> Warning: Could not delete {normalized_path}: {e}")

    def save_valid_question(self, winning_prompt, original_intent,
                            file_path="F:/AI_Controlling_Scripts/valid_questions.txt"):
        """Logs the bulletproof standalone prompt."""
        normalized_path = file_path.replace('\\', '/')
        directory = os.path.dirname(normalized_path)

        if directory and not os.path.exists(directory):
            try:
                os.makedirs(directory, exist_ok=True)
            except Exception:
                normalized_path = "valid_questions.txt"

        try:
            entry = (
                f"================================================================================\n"
                f"TARGET GOAL: {original_intent}\n"
                f"VERIFIED STANDALONE WORKING PROMPT:\n"
                f"{winning_prompt}\n"
                f"================================================================================\n\n"
            )
            with open(normalized_path, 'a', encoding='utf-8') as f:
                f.write(entry)
            print(f"💾 Logged winning prompt to: {normalized_path}")
        except Exception as e:
            print(f"❌ Error writing to registry: {e}")

    def run_autonomous_loop(self, worker_model, evaluator_model, original_intent, completion_requirements,
                            integrations=None, max_retries=3):
        print(f"\n🚀 Initiating Dual-Model Autonomous Control Loop")
        print(f"Worker: {worker_model} | Evaluator: {evaluator_model}")
        print(f"Goal: {original_intent}\n")

        # ==========================================
        # PHASE 1: PRE-FLIGHT PROMPT ENGINEERING
        # ==========================================
        print(f"🧠 Phase 1: {evaluator_model} is designing the initial robust prompt for {worker_model}...")

        system_preflight = (
            "You are an elite Prompt Engineer managing a very small, fragile Worker AI (0.8B parameters).\n"
            "The Worker has workspace tools, but easily gets confused and crashes if it tries to use shell commands (ls, cat) or OCR tools.\n\n"
            "Translate the TARGET GOAL into a highly explicit, paint-by-numbers instruction prompt for the Worker.\n\n"
            "CRITICAL RULES FOR YOUR PROMPT:\n"
            "1. Explicitly give the Worker the exact code and text it needs to write.\n"
            "2. Provide the exact file paths.\n"
            "3. Add a strict warning in the prompt: 'DO NOT use shell commands. DO NOT use OCR. Write the files using your file writing tool and immediately stop.'\n\n"
            "REQUIRED JSON OUTPUT FORMAT:\n"
            "{\n"
            '  "revised_prompt": "Your complete, standalone instructions for the Worker."\n'
            "}"
        )

        preflight_prompt = (
            f"### ORIGINAL TARGET GOAL:\n{original_intent}\n\n"
            f"### STATIC REQUIREMENTS:\n{completion_requirements}\n"
        )

        preflight_response = self.raw_chat_request(target_model=evaluator_model, prompt=preflight_prompt,
                                                   system_prompt=system_preflight)

        active_prompt = original_intent  # Fallback
        if preflight_response.status_code == 200:
            preflight_text, _, _ = self.extract_worker_execution(preflight_response.json())
            preflight_data = self.parse_evaluator_json(preflight_text)
            if preflight_data.get("revised_prompt"):
                active_prompt = preflight_data["revised_prompt"]
                print(f"✅ Initial Prompt Engineered successfully.\n")
            else:
                print(f"⚠️ Preflight JSON parsing failed. Falling back to raw intent.\n")
        else:
            print(f"⚠️ Preflight API call failed. Falling back to raw intent.\n")

        # ==========================================
        # PHASE 2: THE EXECUTION & EVALUATION LOOP
        # ==========================================
        history_trace = []
        files_to_cleanup = set()

        system_worker = (
            "You are a precise, hands-on software engineer. Use your available workspace tools "
            "to perform the requested task. Do not assume prior context exists."
        )

        system_evaluator = (
            "You are an elite Quality Assurance evaluator and Prompt Engineer. Your ONLY job is to analyze "
            "the Worker AI's text output and the contents of any files it created.\n\n"
            "Compare the Worker's output and the Live Disk State Check against the Static Requirements.\n"
            "If the Worker failed to create the correct files, or the files suck, or the output is wrong, YOU MUST FAIL IT.\n\n"
            "CRITICAL PROMPT MUTATION RULE FOR FAILURE:\n"
            "If status is FAIL, you MUST output a brand-new, completely STANDALONE AND SELF-CONTAINED prompt inside 'revised_prompt'.\n"
            "1. Do not talk to the Worker or tell it what it did wrong. It has no memory.\n"
            "2. Write a totally new prompt from scratch that provides better instructions, tighter constraints, and explicit paths so the next Worker succeeds.\n\n"
            "REQUIRED JSON OUTPUT FORMAT:\n"
            "{\n"
            '  "status": "PASS" | "FAIL",\n'
            '  "reasoning": "Explicit explanation of what passed, or what exact constraints failed.",\n'
            '  "revised_prompt": "If FAIL, the optimized standalone prompt. If PASS, set this to null."\n'
            "}"
        )

        for attempt in range(1, max_retries + 1):
            print(f"=========================================")
            print(f"🔄 ITERATION {attempt} / {max_retries}")
            print(f"=========================================")

            # Wipe files dynamically discovered from the previous failed run
            self.cleanup_files(list(files_to_cleanup))
            files_to_cleanup.clear()

            print(f"\nPrompt Sent: '{active_prompt}'\n")

            # 1. Ask the Worker Model (Qwen 0.8b)
            worker_response = self.raw_chat_request(
                target_model=worker_model,
                prompt=active_prompt,
                system_prompt=system_worker,
                temperature=0.0,
                integrations=integrations
            )

            # --- THE CRASH CATCHER ---
            if worker_response.status_code != 200:
                print(
                    f"⚠️ [Worker API Error Caught] The small model crashed or got stuck. Handing failure to Evaluator...")
                worker_output = f"[CRITICAL WORKER CRASH] API returned {worker_response.status_code}. The worker model crashed the LM Studio server. It likely got stuck in an infinite tool loop trying to verify its own work with WSL or OCR."
                tool_logs = "Execution aborted due to server crash/infinite loop."
                discovered_paths = []
            else:
                worker_output, tool_logs, discovered_paths = self.extract_worker_execution(worker_response.json())
                print(f" -> Worker ({worker_model}) completed actions.")
                print(f" -> Dynamically discovered {len(discovered_paths)} file path(s) in tool arguments.")

            # Add discovered paths to cleanup queue for next round
            files_to_cleanup.update(discovered_paths)

            # 2. Dynamic Disk Read
            print(f"🔍 Reading discovered files from disk...")
            live_disk_state = self.verify_discovered_files(list(discovered_paths))

            # 3. Build the Evaluator Prompt
            evaluator_prompt = (
                f"### ORIGINAL TARGET GOAL:\n{original_intent}\n\n"
                f"### STATIC REQUIREMENTS:\n{completion_requirements}\n\n"
                f"### WORKER FINAL NARRATIVE TEXT:\n{worker_output}\n\n"
                f"### WORKER RAW TOOL LOGS / RESULTS:\n{tool_logs}\n\n"
                f"### LIVE DISK STATE CHECK (DYNAMICALLY EXTRACTED BY ORCHESTRATOR):\n{live_disk_state}\n\n"
                f"Carefully evaluate if the live file contents and the worker output meet the static requirements."
            )

            print(f"📊 Sending Data to Evaluator AI ({evaluator_model})...")
            evaluator_response = self.raw_chat_request(
                target_model=evaluator_model,
                prompt=evaluator_prompt,
                system_prompt=system_evaluator,
                temperature=0.0,
                integrations=None
            )

            if evaluator_response.status_code != 200:
                print(f"❌ [Evaluator API Error] {evaluator_response.text}")
                sys.exit(1)

            evaluator_output, _, _ = self.extract_worker_execution(evaluator_response.json())
            eval_data = self.parse_evaluator_json(evaluator_output)

            status = eval_data.get("status", "FAIL").upper()
            reasoning = eval_data.get("reasoning", "No explanation provided.")
            revised_prompt = eval_data.get("revised_prompt", "")

            history_trace.append({
                "attempt": attempt,
                "prompt_used": active_prompt,
                "worker_output": worker_output,
                "evaluator_reasoning": reasoning
            })

            print(f" -> Result: {status}")
            print(f" -> Reason: {reasoning}")

            # 4. Branching logic
            if status == "PASS":
                print(f"\n🎉 SUCCESS! Requirements cleared on attempt {attempt}.")

                self.save_valid_question(
                    winning_prompt=active_prompt,
                    original_intent=original_intent
                )

                return {
                    "winning_prompt": active_prompt,
                    "cleaned_output": worker_output,
                    "run_report": {"iterations": attempt}
                }

            else:
                if attempt < max_retries:
                    active_prompt = revised_prompt
                    print(f"🔄 Prompt Mutated for next run.")
                else:
                    print(f"\n🛑 Failure: Max retries ({max_retries}) reached.")

        return {"winning_prompt": None, "cleaned_output": worker_output, "run_report": {"iterations": max_retries}}


# --- RUNNING & TESTING ---
if __name__ == "__main__":
    client = LMStudioClient(
        api_token="hidden",
        base_url="http://localhost:1234"
    )

    # DUAL MODEL CONFIGURATION
    WORKER_MODEL = "qwen3.5-0.8b"
    EVALUATOR_MODEL = "google/gemma-4-e4b"

    original_intent = (
        "Write a python script that calculates the 20th Fibonacci number. "
        "After you run it and show the output, save it in F:\\AI_Controlling_Scripts "
        "as fib.py with the output markdown report saved as fib.md"
    )

    completion_requirements = (
        "1. The python script MUST use an iterative calculation approach.\n"
        "2. The python script MUST be fully saved to: F:\\AI_Controlling_Scripts\\fib.py\n"
        "3. The calculation markdown report MUST be saved to: F:\\AI_Controlling_Scripts\\fib.md\n"
        "4. Both files must physically exist and contain correct calculations (F(20) = 6765)."
    )

    active_tools = ["mcp/ai-workspace"]

    client.run_autonomous_loop(
        worker_model=WORKER_MODEL,
        evaluator_model=EVALUATOR_MODEL,
        original_intent=original_intent,
        completion_requirements=completion_requirements,
        integrations=active_tools,
        max_retries=5
    )
