from email_agent import (
    UsernamePasswordAuthentication,
    AuthenticationInterface,
    UserCredentials,
    Session,
    StructuredTool,
    EmailData,
    LocalMailbox,
    MailboxInterface,
    EmailState,
    AgentState,
    Reply,
    make_tools,
    get_tool
)
import pytest
from datetime import datetime, timezone

from langchain.agents import create_agent
from langchain.messages import AIMessage, HumanMessage, ToolCall
from langchain.tools import tool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.types import Command

### auth tests
def test_authentication_implementations():
    instance = UsernamePasswordAuthentication()
    assert issubclass(UsernamePasswordAuthentication, AuthenticationInterface)
    assert isinstance(instance, AuthenticationInterface)

# Tests that call functions with the @tool decorator need to be called with the StructuredTool.func attribute or StructuredTool.invoke method (inherited from BaseTool)
# Using .invoke({}) validates a larger part of the tool code (e.g. it includes Pydantic schema validation) and runs the tool the way the agent would run it. Whereas .func() runs just the function's logic, proving that the function works, but not necessarily that the function will work as a tool called by an agent.
# see here: https://reference.langchain.com/python/langchain-core/tools/structured/StructuredTool
def test_successful_username_password_authentication():
    json_credentials_string = '{"username": "username", "password": "password"}'
    user_credentials = UserCredentials(credentials=json_credentials_string)
    
    result = UsernamePasswordAuthentication().authenticate_user(user_credentials.credentials)

    assert result == True

def test_session_is_false_by_default():
    session = Session()

    assert session.authenticated == False

def test_session_is_true_once_authenticated():
    json_credentials_string = '{"username": "username", "password": "password"}'
    user_credentials = UserCredentials(credentials=json_credentials_string)
    
    authentication_result = UsernamePasswordAuthentication().authenticate_user(user_credentials.credentials)
    session = Session(authentication_result)

    assert session.authenticated == True

### get_tool tests
@pytest.mark.parametrize("existing_tool", [("read_email"), ("send_email")])
def test_get_tool_returns_existing_tool(existing_tool):
    tool_name = existing_tool
    tools = make_tools(LocalMailbox)
    result = get_tool(tools, tool_name)
    
    assert isinstance(result, StructuredTool)

def test_get_tool_returns_key_error_when_no_tool_is_found():
    tool_name = "fake_tool"
    tools = make_tools(LocalMailbox)
    with pytest.raises(KeyError, match=f"No tool found with name: {tool_name}"):
        get_tool(tools, tool_name)

### mailbox tests
def test_local_mailbox_implementation():
    instance = LocalMailbox()
    assert issubclass(LocalMailbox, MailboxInterface)
    assert isinstance(instance, MailboxInterface)

def test_local_mailbox_returns_unread_emails():
    instance = LocalMailbox()
    emails = [
        EmailData(id="1", sender="some.sender@example.com", subject="Test subject", content="Hi Alex, how is the langchain academy going? All the best, LangChain.", timestamp=datetime.now(timezone.utc).isoformat()),
        EmailData(id="2", sender="some.sender2@example.com", subject="Test subject 2", content="Hi Alex, how is the langchain academy going 2? All the best, LangChain.", timestamp=datetime.now(timezone.utc).isoformat()),
        EmailData(id="3", sender="some.sender3@example.com", subject="Test subject 3", content="Hi Alex, how is the langchain academy going 3? All the best, LangChain.", timestamp=datetime.now(timezone.utc).isoformat())
    ]
    for email in emails:
        instance.add_email(email)

    unread_emails = instance.get_unread_emails()
    assert len(unread_emails) == 3
    assert unread_emails == emails

def test_local_mailbox_send_reply_stores_replies():
    instance = LocalMailbox()
    reply = Reply(to="some.sender@example.com", subject="Test subject", body="Hi, this is a test reply.")
    instance.send_reply(reply)
    assert instance.replies[-1] == reply

def test_local_mailbox_unread_email_is_removed_after_reply():
    instance = LocalMailbox()
    email = EmailData(id="1", sender="some.sender@example.com", subject="Test subject", content="Hi Alex, how is the langchain academy going? All the best, LangChain.", timestamp=datetime.now(timezone.utc).isoformat())
    instance.add_email(email)
    unread_emails = instance.get_unread_emails()

    reply = Reply(to="some.sender@example.com", subject="Test subject", body="Hi, this is a test reply.")
    for unread_email in unread_emails:
        instance.send_reply(reply)
        instance.mark_email_as_read(unread_email)

    assert len(instance.get_unread_emails()) == 0

### langchain tests
# GenericFakeChatModel does not implement bind_tools, which create_agent calls when you pass tools. 
# Creating a FakeToolCallingModel Subclass so that bind_tools returns the model unchanged
# See unit testing docs for reference: https://docs.langchain.com/oss/python/langchain/test/unit-testing
class FakeToolCallingModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self

def test_agent_calls_expected_tools():
    fake_model = FakeToolCallingModel(messages=iter([
        # Turn 1: the model calls the first tool
        AIMessage(
            content="",
            tool_calls=[ToolCall(name="read_email", args={}, id="call_1")],
        ),
        # Turn 2: the model calls the second tool
        AIMessage(
            content="",
            tool_calls=[ToolCall(name="send_email", args={'body': "Hi LangChain, It's going well, thanks for asking! It's challenging but very interesting. All the best to you too."}, id="call_1")],
        ),
    ]))

    mailbox = LocalMailbox()
    tools = make_tools(mailbox)
    agent = create_agent(
        model=fake_model,
        tools=tools,
        state_schema=EmailState,
        checkpointer=InMemorySaver(),
        middleware=[
            HumanInTheLoopMiddleware(
                interrupt_on={ # specifies which tools do and do not require approval
                    "read_email": False,
                    "send_email": True,
                },
                description_prefix="Tool execution requires approval",
            ),
        ],
    )
    
    email = EmailData(id="1", sender="some.sender@example.com", subject="Test subject", content="Hi Alex, how is the langchain academy going? All the best, LangChain.", timestamp=datetime.now(timezone.utc).isoformat())
    config = {"configurable": {"thread_id": "1"}}
    result = agent.invoke(
        {"messages": [HumanMessage(content="Generate and send a response to the provided email.")], "email": email},
        config=config
        )

    tool_call_messages = [
        m for m in result["messages"] if isinstance(m, AIMessage) and m.tool_calls
    ]
    assert "__interrupt__" in result
    assert len(tool_call_messages) == 2
    assert tool_call_messages[0].tool_calls[0]["name"] == "read_email"
    assert tool_call_messages[1].tool_calls[0]["name"] == "send_email"

def test_agent_stores_replies_after_responding_to_email():
    fake_model = FakeToolCallingModel(messages=iter([
        # Turn 1: the model calls the first tool
        AIMessage(
            content="",
            tool_calls=[ToolCall(name="read_email", args={}, id="call_1")],
        ),
        # Turn 2: the model calls the second tool
        AIMessage(
            content="",
            tool_calls=[ToolCall(name="send_email", args={'body': "Hi LangChain, It's going well, thanks for asking! It's challenging but very interesting. All the best to you too."}, id="call_1")],
        ),
        # Turn 3: the model confirms the email has been sent
        AIMessage(
            content="The email has been generated and sent.",
            tool_calls=[],
        ),
    ]))

    mailbox = LocalMailbox()
    tools = make_tools(mailbox)
    agent = create_agent(
        model=fake_model,
        tools=tools,
        state_schema=EmailState,
        checkpointer=InMemorySaver(),
        middleware=[
            HumanInTheLoopMiddleware(
                interrupt_on={ # specifies which tools do and do not require approval
                    "read_email": False,
                    "send_email": True,
                },
                description_prefix="Tool execution requires approval",
            ),
        ],
    )
    
    email = EmailData(id="1", sender="some.sender@example.com", subject="Test subject", content="Hi Alex, how is the langchain academy going? All the best, LangChain.", timestamp=datetime.now(timezone.utc).isoformat())
    config = {"configurable": {"thread_id": "1"}}
    result = agent.invoke(
        {"messages": [HumanMessage(content="Generate and send a response to the provided email.")], "email": email},
        config=config
        )

    agent.invoke(
            Command( 
                resume={"decisions": [{"type": "approve"}]}
            ), 
            config=config
        )

    assert len(mailbox.replies) == 1