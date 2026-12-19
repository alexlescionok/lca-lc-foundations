from pydantic import BaseModel, Field, EmailStr
from datetime import datetime, timezone
from langchain.tools import tool, ToolRuntime
from langchain_core.tools import StructuredTool
import json
import pytest
from pprint import pprint
from abc import ABC, abstractmethod
from dotenv import load_dotenv

from langchain.agents import create_agent, AgentState
from langchain.messages import HumanMessage

from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.types import Command

import random

load_dotenv()


'''
Requirements:
- authenticate user
- read an email
- sends email with human-in-the-loop

So the flow would be:
1. Authenticate the session.
2. If session is authenticated (True), call the read email function. If False, return permission error.
3. Draft email response and present it to the user.
4. User confirms if they are happy or if edits are required.

Notes:
- Dummy functions are fine, no need to use actual email APIs
- Can store emails in a list or dictionary for simplicity
'''

### Email reading logic
'''
Email would be stored in a dictionary
- The key would be the email id and the value would be the email content
- The value would need to adhere to a specific pydantic model

Initial assumptions:
- All the retrieved emails are unread!
'''

class UserCredentials(BaseModel):
    # TODO, add further validation here on the value of the UserCredentials, e.g. must be a JSON string with username/password, or PAT starting with a specific prefix.
    credentials: str = Field(
        description="The credentials string of the user. For example, a personal access token, or a username/password combination encoded as JSON."
    )

class AuthenticationInterface(ABC):
    """Interface for Authenticating users before they access emails."""

    @abstractmethod
    def authenticate_user(self, credentials: UserCredentials) -> bool:
        """Authenticate user using the provided credentials."""

    # TODO: if authenticated, Session.authenticated should be made True

class UsernamePasswordAuthentication(AuthenticationInterface):
    def authenticate_user(self, credentials: UserCredentials) -> bool:
        """Authenticate user using the provided credentials."""
        data = json.loads(credentials)
        username, password = data["username"], data["password"]

        if username == "username" and password == "password":
            return True
        return False

class Session:
    def __init__(self, authentication_result: bool = False) -> bool:
        self.authenticated = authentication_result

class EmailData(BaseModel):
    id: str = Field(
        description="ID of the email"
    )
    sender: str = Field(
            description="The email of the sender"
        )
    subject: str = Field(
        description="The subject of the email"
    )
    content: str = Field(
                description="The content of the email"
        )
    timestamp: datetime = Field(
                description="Timestamp of when the email was received"
    )

class EmailState(AgentState):
    email: EmailData

class Reply(BaseModel):
    to: EmailStr = Field(
        description="The email of the recepient, e.g. some.recepient@example.com."
    )
    subject: str = Field(
        description="The subject of the email reply, e.g. Regarding LangChain Academy."
    )
    body: str = Field(
        description="The email reply body, e.g. Hi there, here is my reply. Many thanks, Alex."
    )

class MailboxInterface(ABC):
    """Interface for interacting with a mailbox."""

    @abstractmethod
    def get_unread_emails(self) -> list[EmailData]:
        "Retrieve a list of unread emails"

    @abstractmethod
    def mark_email_as_read(self, email: EmailData) -> None:
        "Mark provideed email as read"

    @abstractmethod
    def send_reply(self, reply: Reply) -> None:
        """Send an email reply to the sender."""

class LocalMailbox(MailboxInterface):
    """Local mailbox implementation"""
    def __init__(self) -> None:
        self._unread_emails: list[EmailData] = []
        self.replies: list[Reply] = []
    
    def add_email(self, email: EmailData) -> None:
        self._unread_emails.append(email)
    
    def get_unread_emails(self) -> list[EmailData]:
        return list(self._unread_emails)
    
    # allowing users to mark email as read without checking if it has been replied to because we don't always want to send a reply!
    # TODO: allow to mark email as read (ie .remove()) even if the email has already been removed to make it idempotent
    def mark_email_as_read(self, email: EmailData) -> None:
        self._unread_emails.remove(email)
    
    def send_reply(self, reply: Reply) -> None:
        self.replies.append(reply)

def make_tools(mailbox: MailboxInterface):

    @tool
    def read_email(runtime: ToolRuntime) -> str:
        """Read the email you were asked to respond to."""

        email = runtime.state["email"]
        # Going with XML-style tags to start with as models generally respond well to this
        # Currently, there is no handling for literal '</body>' or '</email>' strings inside the email, which could appear to the agent as though the section ended early
        return (
            f'<email id="{email.id}">\n'
            f'From: {email.sender}\nSubject: {email.subject}\n'
            f'<body>\n{email.content}\n</body>\n</email>'
        )

    @tool
    def send_email(body: str, runtime: ToolRuntime) -> str:
        """Reply to the email you were asked to respond to. Recipient and
        subject are set automatically; only provide the body."""
        email = runtime.state["email"]
        reply = Reply(to=email.sender, subject=f"Re: {email.subject}", body=body)
        mailbox.send_reply(reply)
        return "Email sent."

    return [read_email, send_email]

def get_tool(tools: list, tool_name: str) -> StructuredTool:
    tool = next((t for t in tools if t.name == tool_name), None)
    if tool == None:
        raise KeyError(f"No tool found with name: {tool_name}")
    return tool

def make_demo_emails() -> list[EmailData]:
    now = datetime.now(timezone.utc).isoformat()
    return [
        EmailData(
            id="1",
            sender="some.sender@example.com",
            subject="Re LangChain academy",
            content="Hi Alex, how is the LangChain academy going? All the best, LangChain.",
            timestamp=now,
        ),
        EmailData(
            id="2",
            sender="some.sender@example.com",
            subject="Re other LangChain courses",
            content="Hi Alex, would you be interested in another LangChain academy course? All the best, LangChain.",
            timestamp=now,
        ),
        EmailData(
            id="3",
            sender="some.sender@example.com",
            subject="Re AI frameworks",
            content="Hi Alex, what AI frameworks are you using currently to write AI agents? All the best, Some Sender.",
            timestamp=now,
        ),
    ]

def run_agent(session: Session, mailbox: MailboxInterface, emails: list[EmailData] | None = None):
    if not session.authenticated:
        raise PermissionError("Not authenticated.")
                              
    for email in emails:
        mailbox.add_email(email)

    unread_emails = mailbox.get_unread_emails()

    tools = make_tools(mailbox)

    # TODO: consider how memory will be used, ie how will the agent learn to communicate in the style of the user (e.g. dream pipeline on previously sent emails?, or maybe something from module 2 on context?)
    agent = create_agent(
        model="ollama:gemma4",
        tools=tools,
        state_schema=EmailState,
        checkpointer=InMemorySaver(),
        middleware=[
            # Generally, there are 3 main reasons for including human in the loop middleware: sensitive actions, handling missing context, debugging agents
            # This example will go over a sensitive action, however, the same approach would be taken for handling missing context and debugging agents!
            # docs: https://docs.langchain.com/oss/python/langchain/human-in-the-loop (see configuration options section for config specifics)
            HumanInTheLoopMiddleware(
                interrupt_on={ # specifies which tools do and do not require approval
                    "read_email": False,
                    "send_email": True,
                },
                description_prefix="Tool execution requires approval",
            ),
        ],
    )

    for email in unread_emails:
        config = {"configurable": {"thread_id": str(random.randint(0, 100))}}
        response_before_approval = agent.invoke(
            {"messages": [HumanMessage(content=f"Generate and send a response to the provided email.")], "email": email},
            config=config
        )

        print("Response before approval:")
        pprint(response_before_approval)

        # Assumes the email is good and auto-approves (if auto-approval was actually set, then we would simply set "send_email": False,)
        # TODO: add logic for saying yes or no, e.g. in the terminal to start with.
        response_after_approval = agent.invoke(
            Command( 
                resume={"decisions": [{"type": "approve"}]}
            ), 
            config=config
        )

        print("Response after approval:")
        pprint(response_after_approval)
        print(mailbox.replies)

# Local
def __main__():
    session = Session()
    session.authenticated = True
    run_agent(session, LocalMailbox(), make_demo_emails())

__main__()