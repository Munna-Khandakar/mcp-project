import {Anthropic} from "@anthropic-ai/sdk";
import {
    MessageParam,
    Tool,
} from "@anthropic-ai/sdk/resources/messages/messages.mjs";

import {Client} from "@modelcontextprotocol/sdk/client/index.js";
import {StreamableHTTPClientTransport} from "@modelcontextprotocol/sdk/client/streamableHttp.js";

import express from "express";
import type {RequestHandler} from "express";
import cors from "cors";

// Configuration constants - define all values here
const ANTHROPIC_API_KEY = '';
const MCP_SERVER_URL = 'http://localhost:3078/mcp';
const SERVER_PORT = 3000;


class MCPClient {
    private mcp: Client;
    private anthropic: Anthropic;
    private transport: StreamableHTTPClientTransport | null = null;
    public tools: Tool[] = [];
    private apiToken: string;

    constructor(apiToken: string) {
        this.apiToken = apiToken;
        // Initialize Anthropic client and MCP client
        this.anthropic = new Anthropic({
            apiKey: ANTHROPIC_API_KEY,
        });
        this.mcp = new Client({name: "mcp-client-http", version: "1.0.0"});
    }

    async connectToServer() {
        /**
         * Connect to MCP server using StreamableHTTPClientTransport with API token
         */
        try {
            const url = new URL(MCP_SERVER_URL);
            url.searchParams.set('api_token', this.apiToken);
            this.transport = new StreamableHTTPClientTransport(url);

            // Connect to server
            await this.mcp.connect(this.transport);

            // List available tools
            const toolsResult = await this.mcp.listTools();
            this.tools = toolsResult.tools.map((tool) => {
                return {
                    name: tool.name,
                    description: tool.description,
                    input_schema: tool.inputSchema,
                };
            });
            console.log(
                "Connected to MCP server with tools:",
                this.tools.map(({name}) => name),
            );
        } catch (e) {
            console.log("Failed to connect to MCP server: ", e);
            throw e;
        }
    }

    async processQuery(query: string) {
        /**
         * Process a query using Claude and available tools
         *
         * @param query - The user's input query
         * @returns Processed response as a string
         */
        const messages: MessageParam[] = [
            {
                role: "user",
                content: query,
            },
        ];

        // Initial Claude API call
        const response = await this.anthropic.messages.create({
            model: "claude-3-5-sonnet-20241022",
            max_tokens: 1000,
            messages,
            tools: this.tools,
        });

        // Process response and handle tool calls
        const finalText = [];
        const toolResults = [];

        for (const content of response.content) {
            if (content.type === "text") {
                finalText.push(content.text);
            } else if (content.type === "tool_use") {
                // Execute tool call
                const toolName = content.name;
                const toolArgs = content.input as { [x: string]: unknown } | undefined;

                const result = await this.mcp.callTool({
                    name: toolName,
                    arguments: toolArgs,
                });
                toolResults.push(result);
                finalText.push(
                    `[Calling tool ${toolName} with args ${JSON.stringify(toolArgs)}]`,
                );

                // Continue conversation with tool results
                messages.push({
                    role: "user",
                    content: result.content as string,
                });

                // Get next response from Claude
                const response = await this.anthropic.messages.create({
                    model: "claude-3-5-sonnet-20241022",
                    max_tokens: 1000,
                    messages,
                });

                finalText.push(
                    response.content[0].type === "text" ? response.content[0].text : "",
                );
            }
        }

        return finalText.join("\n");
    }

    async cleanup() {
        /**
         * Clean up resources
         */
        await this.mcp.close();
    }
}

async function main() {
    const app = express();

    // Middleware
    app.use(cors());
    app.use(express.json());

    // Health check endpoint - no MCP connection needed
    const healthCheck: RequestHandler = (_req, res) => {
        res.json({
            status: 'ok', 
            message: 'MCP client server is running',
            endpoints: {
                health: 'GET /health',
                chat: 'POST /chat (requires Authorization header)'
            }
        });
    };
    app.get('/health', healthCheck);

    // LLM interaction endpoint
    const chatHandler: RequestHandler = async (req, res) => {
        try {
            const {query} = req.body;
            if (!query) {
                res.status(400).json({error: 'Query is required'});
                return;
            }

            // Get API token from Authorization header
            const authHeader = req.headers.authorization;
            if (!authHeader || !authHeader.startsWith('Bearer ')) {
                res.status(401).json({error: 'Authorization header with Bearer token is required'});
                return;
            }
            
            const apiToken = authHeader.substring(7); // Remove 'Bearer ' prefix
            
            // Create new MCP client for this request
            const requestMcpClient = new MCPClient(apiToken);
            
            try {
                await requestMcpClient.connectToServer();
                const response = await requestMcpClient.processQuery(query);
                res.json({response});
            } finally {
                // Clean up the client connection
                await requestMcpClient.cleanup();
            }
        } catch (error) {
            console.error('Error processing query:', error);
            res.status(500).json({error: 'Failed to process query'});
        }
    };
    app.post('/chat', chatHandler);

    app.listen(SERVER_PORT, () => {
        console.log(`Server running on port ${SERVER_PORT}`);
        console.log(`Health check: http://localhost:${SERVER_PORT}/health`);
        console.log(`Chat endpoint: http://localhost:${SERVER_PORT}/chat`);
        console.log(`MCP server URL: ${MCP_SERVER_URL}`);
        console.log('Server ready to handle parallel requests with per-request MCP clients');
    });

    // Handle graceful shutdown
    process.on('SIGTERM', () => {
        console.log('SIGTERM received. Shutting down gracefully...');
        process.exit(0);
    });
}

main().catch(console.error);