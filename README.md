## AN AI AGENT RUNNING WITH A LOCAL AI MODEL 
The purpose is to get the current weather of any city in the world .

#### Tools:
- get_current_time_in_timezone : A tool that fetches the current local time in a specified timezone.
- get_weather : Get the current weather for a city using Open-Meteo.

#### Model and inferencement:
This agent is actually use qwen2:7b served by ollama. 
we inference the llm model using LiteLLMModel library. 

```python 
model = LiteLLMModel(
    model_id=MODEL_ID,
    api_base=MODEL_ENDPOINT,
    num_ctx=8192,
    max_tokens=2096,
    temperature=0.5,
)
```