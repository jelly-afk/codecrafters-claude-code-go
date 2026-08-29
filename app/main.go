package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"strings"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
)

const defaultBaseURL = "https://openrouter.ai/api/v1"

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

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	prompt, err := parsePrompt()
	if err != nil {
		return err
	}

	apiKey, baseURL, err := loadConfig()
	if err != nil {
		return err
	}

	client := openai.NewClient(option.WithAPIKey(apiKey), option.WithBaseURL(baseURL))
	return runAgent(client, prompt)
}

func parsePrompt() (string, error) {
	var prompt string
	flag.StringVar(&prompt, "p", "", "Prompt to send to LLM")
	flag.Parse()

	if strings.TrimSpace(prompt) == "" {
		return "", errors.New("prompt must not be empty")
	}

	return prompt, nil
}

func loadConfig() (string, string, error) {
	apiKey := strings.TrimSpace(os.Getenv("OPENROUTER_API_KEY"))
	baseURL := strings.TrimSpace(os.Getenv("OPENROUTER_BASE_URL"))
	if baseURL == "" {
		baseURL = defaultBaseURL
	}
	if apiKey == "" {
		return "", "", errors.New("env variable OPENROUTER_API_KEY not found")
	}
	return apiKey, baseURL, nil
}

func runAgent(client openai.Client, prompt string) error {
	messages := []openai.ChatCompletionMessageParamUnion{
		{
			OfUser: &openai.ChatCompletionUserMessageParam{
				Content: openai.ChatCompletionUserMessageParamContentUnion{
					OfString: openai.String(prompt),
				},
			},
		},
	}

	for {
		resp, err := callAPI(client, messages)
		if err != nil {
			return err
		}
		if len(resp.Choices) == 0 {
			return errors.New("no choices in response")
		}

		choice := resp.Choices[0]
		if len(choice.Message.ToolCalls) == 0 {
			if choice.Message.Content != "" {
				fmt.Println(choice.Message.Content)
			}
			return nil
		}

		messages = append(messages, choice.Message.ToParam())
		for _, toolCall := range choice.Message.ToolCalls {
			result, err := executeTool(toolCall)
			if err != nil {
				result = fmt.Sprintf("tool error: %v", err)
			}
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
}

func callAPI(client openai.Client, messages []openai.ChatCompletionMessageParamUnion) (*openai.ChatCompletion, error) {
	return client.Chat.Completions.New(context.Background(),
		openai.ChatCompletionNewParams{
			Model:    "anthropic/claude-haiku-4.5",
			Messages: messages,
			Tools:    toolDefinitions(),
		},
	)
}

func toolDefinitions() []openai.ChatCompletionToolUnionParam {
	return []openai.ChatCompletionToolUnionParam{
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
				Parameters: openai.FunctionParameters{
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
					"required": []string{"file_path", "content"},
				},
			},
		),
		openai.ChatCompletionFunctionTool(
			openai.FunctionDefinitionParam{
				Name:        "Bash",
				Description: openai.String("Execute a shell command"),
				Parameters: openai.FunctionParameters{
					"type": "object",
					"properties": map[string]any{
						"command": map[string]any{
							"type":        "string",
							"description": "The command to execute",
						},
					},
					"required": []string{"command"},
				},
			},
		),
	}
}

func executeTool(tl openai.ChatCompletionMessageToolCallUnion) (string, error) {
	switch tl.Function.Name {
	case "Read":
		var args ReadArgs
		if err := json.Unmarshal([]byte(tl.Function.Arguments), &args); err != nil {
			return "", fmt.Errorf("parse Read arguments: %w", err)
		}
		data, err := os.ReadFile(args.FilePath)
		if err != nil {
			return "", fmt.Errorf("read %q: %w", args.FilePath, err)
		}
		return string(data), nil

	case "Write":
		var args WriteArgs
		if err := json.Unmarshal([]byte(tl.Function.Arguments), &args); err != nil {
			return "", fmt.Errorf("parse Write arguments: %w", err)
		}
		if err := os.WriteFile(args.FilePath, []byte(args.Content), 0o644); err != nil {
			return "", fmt.Errorf("write %q: %w", args.FilePath, err)
		}
		return fmt.Sprintf("Wrote %d bytes to %s", len(args.Content), args.FilePath), nil

	case "Bash":
		var args BashArgs
		if err := json.Unmarshal([]byte(tl.Function.Arguments), &args); err != nil {
			return "", fmt.Errorf("parse Bash arguments: %w", err)
		}
		cmd := exec.Command("bash", "-lc", args.Command)
		output, err := cmd.CombinedOutput()
		if err != nil {
			return "", fmt.Errorf("bash command failed: %w: %s", err, strings.TrimSpace(string(output)))
		}
		return string(output), nil

	default:
		return "", fmt.Errorf("unknown tool: %s", tl.Function.Name)
	}
}
