import os
import httpx
import json
import subprocess
from abc import ABC
from typing import Callable, Union, Dict, Any, Union

### when use tgi model
api_key = '-' 

def build_llama2_prompt(messages):
    startPrompt = "<s>[INST] "
    endPrompt = " [/INST]"
    conversation = []
    for index, message in enumerate(messages):
        if message["role"] == "system" and index == 0:
            conversation.append(f"<<SYS>>\n{message['content']}\n<</SYS>>\n\n")
        elif message["role"] == "user":
            conversation.append(message["content"].strip())
        else:
            conversation.append(f" [/INST] {message['content'].strip()}</s><s>[INST] ")

    return startPrompt + "".join(conversation) + endPrompt


class LongerThanContextError(Exception):
    pass

class ChatOpenAICompatible(ABC):
    def __init__(
        self,
        end_point: str,
        model="gemini-pro",
        system_message: str = "You are a helpful assistant.",
        prompt_log_path: Union[str, None] = None,
        other_parameters: Union[Dict[str, Any], None] = None,
    ):
        api_key = os.environ.get("OPENAI_API_KEY", "-")
        self.end_point = end_point
        self.model = model
        self.system_message = system_message
        self.prompt_log_path = prompt_log_path
        self.request_context = {}
        
        
        if self.model.startswith("gemini-pro"):
            proc_result = subprocess.run(["gcloud", "auth", "print-access-token"], capture_output=True, text=True)
            access_token = proc_result.stdout.strip()
            self.headers = {     "Authorization": f"Bearer {access_token}",
                                "Content-Type": "application/json",
                            }
        elif self.model.startswith("tgi"):
            self.headers = {
                        'Content-Type': 'application/json'
                    }   
        else:
            self.headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            self.other_parameters = {} if other_parameters is None else other_parameters

    def parse_response(self, response: httpx.Response) -> str:
        if self.model.startswith(("gpt", "deepseek")):
            response_out = response.json()
            return response_out["choices"][0]["message"]["content"]
        elif self.model.startswith("gemini-pro"):
            response_out = response.json()
            return response_out["candidates"][0]["content"]["parts"][0]["text"]
        elif self.model.startswith("tgi"):
            response_out = response.json()#[0]
            return response_out["generated_text"]
        else:
            raise NotImplementedError(f"Model {self.model} not implemented")

    def set_request_context(
        self, symbol: str, cur_date: str, run_mode: str
    ) -> None:
        self.request_context = {
            "symbol": symbol,
            "date": cur_date,
            "mode": run_mode,
        }

    def _log_llm_request(self, payload: str) -> None:
        if not self.prompt_log_path:
            return
        if self.request_context.get("mode") != "test":
            return
        os.makedirs(os.path.dirname(self.prompt_log_path), exist_ok=True)
        with open(self.prompt_log_path, "a", encoding="utf-8") as log_file:
            log_file.write("=== LLM REQUEST ===\n")
            if self.request_context:
                log_file.write(
                    f"symbol={self.request_context.get('symbol')} "
                    f"date={self.request_context.get('date')} "
                    f"mode={self.request_context.get('mode')}\n"
                )
            log_file.write(payload)
            if not payload.endswith("\n"):
                log_file.write("\n")
            log_file.write("=== END LLM REQUEST ===\n\n")

    def _log_llm_response(self, response_text: str) -> None:
        if not self.prompt_log_path:
            return
        if self.request_context.get("mode") != "test":
            return
        os.makedirs(os.path.dirname(self.prompt_log_path), exist_ok=True)
        with open(self.prompt_log_path, "a", encoding="utf-8") as log_file:
            log_file.write("=== LLM RESPONSE ===\n")
            if self.request_context:
                log_file.write(
                    f"symbol={self.request_context.get('symbol')} "
                    f"date={self.request_context.get('date')} "
                    f"mode={self.request_context.get('mode')}\n"
                )
            log_file.write(response_text)
            if not response_text.endswith("\n"):
                log_file.write("\n")
            log_file.write("=== END LLM RESPONSE ===\n\n")

    def guardrail_endpoint(self) -> Callable:
        def end_point(input: str | None = None, **kwargs) -> str:
            # Guardrails API changed across versions: older versions call the LLM
            # function with a positional prompt string, newer versions may pass
            # `messages=[...]` and/or other kwargs only.
            if input is None:
                if "prompt" in kwargs and isinstance(kwargs["prompt"], str):
                    input = kwargs["prompt"]
                elif "input" in kwargs and isinstance(kwargs["input"], str):
                    input = kwargs["input"]
                elif "messages" in kwargs and isinstance(kwargs["messages"], list):
                    # Convert Guardrails messages format to a plain user prompt.
                    # Prefer the last user content if present.
                    user_contents = []
                    for msg in kwargs["messages"]:
                        if not isinstance(msg, dict):
                            continue
                        role = msg.get("role")
                        content = msg.get("content")
                        if role == "user" and isinstance(content, str):
                            user_contents.append(content)
                    if user_contents:
                        input = user_contents[-1]
                if input is None:
                    raise TypeError(
                        "Guardrails LLM callable expected a prompt string but "
                        "received no compatible `input`/`prompt`/`messages` payload."
                    )
            input_str = [
                    # {"role": "system", "content": f"{self.system_message}"},
                    {"role": "system", "content": "You are a helpful assistant only capable of communicating with valid JSON, and no other text."},
                    {"role": "user", "content": f"{input}"},
                ]
            
            if self.model.startswith("gemini-pro"):
                input_prompts = {"role": "USER",
                                "parts": { "text": input_str[1]["content"]}
                                    }
                payload = {"contents": input_prompts,
                            "generation_config": {
                                                "temperature": 0.2,
                                                "top_p": 0.1,
                                                "top_k": 16,
                                                "max_output_tokens": 2048,
                                                "candidate_count": 1,
                                                "stop_sequences": []
                                                },
                            "safety_settings": {
                                                "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                                                "threshold": "BLOCK_LOW_AND_ABOVE"
                                                }
                        }
                self._log_llm_request(json.dumps(payload, indent=4))
                response = httpx.post(url = self.end_point, headers= self.headers, json=payload, timeout=600.0 )
                
            elif self.model.startswith("tgi"):
                llama_input_str = build_llama2_prompt(input_str)
                # print(llama_input_str)
                
                payload = {
                "inputs": llama_input_str,
                "parameters": {
                                "do_sample": True,
                                "top_p": 0.6,
                                "temperature": 0.8,
                                "top_k": 50,
                                "max_new_tokens": 256,
                                "repetition_penalty": 1.03,
                                "stop": ["</s>"]
                            }
                            }

                # payload = json.dumps(payload)
                self._log_llm_request(json.dumps(payload, indent=4))
                response = httpx.post(
                    self.end_point, headers=self.headers, json=payload, timeout=600.0  # type: ignore
                )
            else:
                payload = {
                    "model": self.model,  # or another model like "gpt-4.0-turbo"
                    "messages": input_str,
                }
                payload.update(self.other_parameters)
                payload = json.dumps(payload, indent=4)
                self._log_llm_request(payload)
            
            
                response = httpx.post(
                    self.end_point, headers=self.headers, data=payload, timeout=600.0  # type: ignore
                )
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as e:
                if (response.status_code == 422) and ("must have less than" in response.text):
                    raise LongerThanContextError
                else:
                    raise e

            parsed = self.parse_response(response)
            self._log_llm_response(parsed)
            return parsed

        return end_point
