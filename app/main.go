package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"strings"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/shared"
)

func main() {
	var prompt string
	flag.StringVar(&prompt, "p", "", "Prompt to send to LLM")
	flag.Parse()

	if prompt == "" {
		panic("Prompt must not be empty")
	}

	apiKey := os.Getenv("OPENROUTER_API_KEY")
	baseUrl := os.Getenv("OPENROUTER_BASE_URL")
	if baseUrl == "" {
		baseUrl = "https://openrouter.ai/api/v1"
	}

	if apiKey == "" {
		panic("Env variable OPENROUTER_API_KEY not found")
	}

	client := openai.NewClient(option.WithAPIKey(apiKey), option.WithBaseURL(baseUrl))
	messages := make([]openai.ChatCompletionMessageParamUnion, 0)
	messages = append(messages, openai.ChatCompletionMessageParamUnion{
		OfUser: &openai.ChatCompletionUserMessageParam{
			Content: openai.ChatCompletionUserMessageParamContentUnion{
				OfString: openai.String(prompt),
			},
		},
	})
	for {

		resp, err := call_api(client, messages)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		if len(resp.Choices) == 0 {
			panic("No choices in response")
		}
		if len(resp.Choices[0].Message.ToolCalls) <= 0 {
			fmt.Println(resp.Choices[0].Message.Content)
			break
		}
		messages = append(messages, resp.Choices[0].Message.ToParam())
		for _, toolCall := range resp.Choices[0].Message.ToolCalls {
			result := execute_tool(toolCall)
			messages = append(messages, openai.ChatCompletionMessageParamUnion{
				OfTool: &openai.ChatCompletionToolMessageParam{
					Role:       "tool",
					ToolCallID: toolCall.ID,
					Content: openai.ChatCompletionToolMessageParamContentUnion{
						OfString: openai.String(result),
					},
				},
			})

		}
	}
	// You can use print statements as follows for debugging, they'll be visible when running tests.
	// fmt.Fprintln(os.Stderr, "Logs from your program will appear here!")
}

type ReadArgs struct {
	FilePath string `json:"file_path"`
}

type WriteArgs struct {
	FilePath string `json:"file_path"`
	Content  string `json:"content"`
}

type BashArgs struct {
	Command string `json:"command"`
}

var tools []openai.ChatCompletionToolUnionParam = []openai.ChatCompletionToolUnionParam{
	openai.ChatCompletionFunctionTool(
		openai.FunctionDefinitionParam{
			Name:        "Read",
			Description: openai.String("Read and return the contents of a file"),
			Parameters: openai.FunctionParameters{
				"type": "object",
				"properties": map[string]any{
					"file_path": map[string]any{
						"type":        "string",
						"description": "The path to the file to read",
					},
				},
				"required": []string{"file_path"},
			},
		},
	),
	openai.ChatCompletionFunctionTool(
		openai.FunctionDefinitionParam{
			Name:        "Write",
			Description: openai.String("Write content to a file"),
			Parameters: shared.FunctionParameters{
				"type": "object",
				"properties": map[string]any{
					"file_path": map[string]any{
						"type":        "string",
						"description": "The path of the file to write to",
					},
					"content": map[string]any{
						"type":        "string",
						"description": "The content to write to the file",
					},
				},
			},
		},
	),
	openai.ChatCompletionFunctionTool(
		openai.FunctionDefinitionParam{
			Name:        "Bash",
			Description: openai.String("Execute a shell command"),
			Parameters: shared.FunctionParameters{
				"type": "object",
				"properties": map[string]any{
					"command": map[string]any{
						"type":        "string",
						"description": "The command to execute",
					},
				},
			},
		},
	),
}

func call_api(client openai.Client, messages []openai.ChatCompletionMessageParamUnion) (res *openai.ChatCompletion, err error) {
	return client.Chat.Completions.New(context.Background(),
		openai.ChatCompletionNewParams{
			Model:    "anthropic/claude-haiku-4.5",
			Messages: messages,
			Tools:    tools,
		},
	)
}

func execute_tool(tl openai.ChatCompletionMessageToolCallUnion) string {
	switch tl.Function.Name {
	case "Read":
		var readArgs ReadArgs
		err := json.Unmarshal([]byte(tl.Function.Arguments), &readArgs)
		if err != nil {
			panic(err)
		}
		data, err := os.ReadFile(readArgs.FilePath)
		if err != nil {
			panic(err)
		}
		return string(data)
	case "Write":
		var writeArgs WriteArgs
		err := json.Unmarshal([]byte(tl.Function.Arguments), &writeArgs)
		if err != nil {
			panic(err)
		}
		err = os.WriteFile(writeArgs.FilePath, []byte(writeArgs.Content), os.ModeAppend)
		if err != nil {
			panic(err)
		}
	case "Bash":
		var bashArgs BashArgs
		err := json.Unmarshal([]byte(tl.Function.Arguments), &bashArgs)
		if err != nil {
			panic(err)
		}
		args := strings.Split(bashArgs.Command, " ")
		var cmd *exec.Cmd
		if len(args) == 1 {
			cmd = exec.Command(args[0])
		} else if len(args) >= 2 {

			cmd = exec.Command(args[0], args[1:]...)
		}
		res, _ := cmd.CombinedOutput()
		return string(res)
	}
	return ""
}
