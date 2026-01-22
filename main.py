import os

from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions, cli, JobProcess
from livekit.plugins import deepgram, silero, cartesia, openai

from dotenv import load_dotenv

load_dotenv()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    agent = Agent(
        instructions="You are a voice assistant. Pretend we're having a human conversation, no special formatting or headings, just natural speech.",
        vad=ctx.proc.userdata["vad"],
        stt=deepgram.STT(),
        llm=openai.LLM(
            base_url="https://api.cerebras.ai/v1",
            api_key=os.environ["CEREBRAS_API_KEY"],
            model="llama3.1-8b",
        ),
        tts=cartesia.TTS(voice="248be419-c632-4f23-adf1-5324ed7dbf1d"),
    )

    await ctx.connect()

    session = AgentSession()
    await session.start(agent, room=ctx.room)
    await session.say("Hi there, how are you doing today?", allow_interruptions=True)


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
