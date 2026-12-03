from email_agent import (
    UsernamePasswordAuthentication,
    AuthenticationInterface,
    UserCredentials,
    Session,
    StructuredTool,
    EmailData,
    DictionaryMailbox,
    MailboxInterface,
    EmailState,
    AgentState,
    make_tools,
    get_tool
)
import pytest
from datetime import datetime, timezone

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
    session = Session()
    session.authenticated = True
    tool_name = existing_tool

    # test_emails = {
    #         "1": EmailData(id="1", sender="some.sender@example.com", content="Hi, this is some test content.", timestamp=datetime.now(timezone.utc).isoformat())
    #     }

    # TODO - make_tools only takes mailbox as argument
    tools = make_tools(DictionaryMailbox)
    # tools = make_tools(test_emails, session)
    result = get_tool(tools, tool_name)
    
    assert isinstance(result, StructuredTool)

def test_get_tool_returns_key_error_when_no_tool_is_found():
    session = Session()
    session.authenticated = True
    tool_name = "fake_tool"

    # test_emails = {
    #         "1": EmailData(id="1", sender="some.sender@example.com", subject="Test subject", content="Hi, this is some test content.", timestamp=datetime.now(timezone.utc).isoformat())
    #     }
    
    tools = make_tools(DictionaryMailbox)
    with pytest.raises(KeyError, match=f"No tool found with name: {tool_name}"):
        get_tool(tools, tool_name)

### read_email tests
def test_dictionary_mailbox_implementation():
    instance = DictionaryMailbox()
    assert issubclass(DictionaryMailbox, MailboxInterface)
    assert isinstance(instance, MailboxInterface)

# TODO: move test for authentication outside of tool
# def test_read_emails_raises_permission_error_without_authentication():
#     session = Session()
#     tool_name = "read_emails"

#     test_emails = {
#                 "1": EmailData(id="1", sender="some.sender@example.com", content="Hi, this is some test content.", timestamp=datetime.now(timezone.utc).isoformat())
#             }
    
#     tools = make_tools(test_emails, session)

#     read_emails = get_tool(tools, tool_name)

#     with pytest.raises(PermissionError, match="Not authenticated."):
#         read_emails.invoke({})

# def test_read_emails_returns_expected_email_content():
#     session = Session()
#     session.authenticated = True
    
#     tool_name = "read_emails"

#     test_emails = {
#             "1": EmailData(sender="some.sender@example.com", content="Hi, this is some test content.", timestamp=datetime.now(timezone.utc).isoformat())
#         }
    
#     tools = make_tools(test_emails, session)
#     read_emails = get_tool(tools, tool_name)

#     result = read_emails.invoke({})

#     assert test_emails["1"].content in result

#     # assert "email id" in result