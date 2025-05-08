import asyncio
from fastmcp import Client
import anyio

async def main_test():
    print("Connecting to MCP server at http://127.0.0.1:8888/sse...")
    client = Client("http://127.0.0.1:8888/sse")
    
    async with client:
        # Test basic connection with ping
        print("\nTesting connection with ping...")
        await client.ping()
        print("Ping successful!")
        
        # List available resources
        print("\nListing server resources...")
        resources = await client.list_resources()
        for i, resource in enumerate(resources, 1):
            print(f"{i}. {resource.uri}")
        
        # List available tools
        tools = await client.list_tools()
        print("\n=== Available Tools ===")
        for tool in tools:
            print(f"- {tool.name}: {tool.description}")
        
        # Test first tool if available
        if tools:
            first_tool = tools[0].name
            print(f"\nTesting tool: {first_tool}")
            try:
                result = await client.call_tool(first_tool, {})
                print(f"Tool result: {result}")
            except Exception as e:
                print(f"Tool error: {str(e)}")

if __name__ == "__main__":
    anyio.run(main_test)