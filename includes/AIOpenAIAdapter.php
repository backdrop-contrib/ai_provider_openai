<?php

/**
 * @file
 * OpenAI adapter for AI core.
 */

class AIOpenAIAdapter extends AIAdapterBase {

  /**
   * OpenAI API base URL.
   *
   * @var string
   */
  protected $baseUrl = 'https://api.openai.com/v1';

  /** @var array|null Catalog reused across capability lookups. */
  protected $models;

  /**
   * {@inheritdoc}
   */
  protected function getDefaultHeaders(): array {
    return [
      'Authorization' => 'Bearer ' . $this->apiKey,
    ];
  }

  /**
   * {@inheritdoc}
   */
  public function getModels(): array {
    if ($this->models !== NULL) {
      return $this->models;
    }
    $models = [];

    try {
      $result = $this->makeRequest($this->baseUrl . '/models', [], [], 'GET', 10);
      foreach ($result['data'] ?? [] as $model) {
        $id = $model['id'] ?? NULL;
        if (empty($id)) {
          continue;
        }
        // Preserve the full catalog so new families can be assigned manually.
        $models[$id] = $model['id'];
      }
    }
    catch (\Exception $e) {
      watchdog('ai_provider_openai', 'Failed to fetch OpenAI models: @message', ['@message' => $e->getMessage()], WATCHDOG_WARNING);
    }

    if (!empty($models)) {
      asort($models);
    }

    return $this->models = $models;
  }

  /**
   * {@inheritdoc}
   */
  public function getModelsByCapability($capability): array {
    $models = $this->getModels();
    $capability = ai_normalize_capability_name($capability);
    // /models has no capability metadata. Keep these fallback rules narrow;
    // the central UI can classify new families without a code update.
    $chat_models = array_filter($models, function ($id) {
      return preg_match('/^(gpt-|o[1-9])/', $id)
        && !preg_match('/image|tts|transcribe|realtime|audio|instruct|search|deep-research|codex|computer-use|embedding/', $id);
    }, ARRAY_FILTER_USE_KEY);
    switch ($capability) {
      case 'text':
      case 'chat':
        $filtered = $chat_models;
        break;

      case 'vision':
        $filtered = array_filter($chat_models, function ($id) {
          return (bool) preg_match('/^(gpt-4o|gpt-4\.1|gpt-4-turbo|gpt-[5-9]|o[34])/', $id);
        }, ARRAY_FILTER_USE_KEY);
        break;

      case 'tool_calling':
        $filtered = array_filter($chat_models, function ($id) {
          return !preg_match('/^o1-(preview|mini)/', $id);
        }, ARRAY_FILTER_USE_KEY);
        break;

      case 'thinking':
        $filtered = array_filter($chat_models, function ($id) {
          return (bool) preg_match('/^(o[1-9]|gpt-[5-9])/', $id);
        }, ARRAY_FILTER_USE_KEY);
        break;

      case 'embeddings':
      case 'embedding':
        $filtered = array_filter($models, function ($id) {
          return strpos($id, 'text-embedding-') === 0;
        }, ARRAY_FILTER_USE_KEY);
        break;

      case 'image':
        $filtered = array_filter($models, function ($id) {
          return strpos($id, 'dall-e') === 0 || strpos($id, 'gpt-image') === 0;
        }, ARRAY_FILTER_USE_KEY);
        break;

      case 'tts':
        $filtered = array_filter($models, function ($id) {
          return strpos($id, 'tts-') === 0 || strpos($id, 'gpt-4o-mini-tts') === 0;
        }, ARRAY_FILTER_USE_KEY);
        break;

      case 'stt':
        $filtered = array_filter($models, function ($id) {
          return strpos($id, 'whisper-') === 0 || (strpos($id, 'gpt-4o') === 0 && strpos($id, '-transcribe') !== FALSE);
        }, ARRAY_FILTER_USE_KEY);
        break;

      case 'moderation':
        $filtered = array_filter($models, function ($id) {
          return strpos($id, 'text-moderation-') === 0 || strpos($id, 'omni-moderation-') === 0;
        }, ARRAY_FILTER_USE_KEY);
        break;

      case 'decision':
        // The only model POST /v1/decisions accepts, per the Decisions guide.
        $filtered = array_intersect_key($models, ['gpt-6-luna' => TRUE]);
        break;

      default:
        $filtered = [];
        break;
    }

    backdrop_alter('ai_model_capabilities', $filtered, $capability, $this);
    return $filtered;
  }

  /**
   * {@inheritdoc}
   */
  public function completions(string $model, string $prompt, $temperature, $max_tokens = 512, bool $stream_response = FALSE) {
    try {
      $payload = [
        'model' => $model,
        'prompt' => trim($prompt),
        'temperature' => (float) $temperature,
      ];
      if ((int) $max_tokens > 0) {
        $payload['max_tokens'] = (int) $max_tokens;
      }

      if ($stream_response) {
        // Without stream=true the API returns one JSON object, which the
        // SSE line parser silently discards.
        $payload['stream'] = TRUE;
        return $this->buildStreamingResponse($this->baseUrl . '/completions', [
          'method' => 'POST',
          'headers' => array_merge([
            'Accept' => 'text/event-stream',
            'Content-Type' => 'application/json',
          ], $this->getDefaultHeaders()),
          'data' => json_encode($payload),
          'timeout' => 300,
        ], function ($data) {
          return $data['choices'][0]['delta']['content'] ?? $data['choices'][0]['text'] ?? '';
        });
      }

      $result = $this->makeRequest($this->baseUrl . '/completions', $payload, [], 'POST', 300);
      return trim($result['choices'][0]['text'] ?? '');
    }
    catch (\Exception $e) {
      watchdog('ai_provider_openai', 'Completions error: @message', ['@message' => $e->getMessage()], WATCHDOG_ERROR);
      throw $e;
    }
  }

  /**
   * {@inheritdoc}
   */
  public function chat(string $model, array $messages, $temperature, $max_tokens = 1024, bool $stream_response = FALSE, array $context_extra = []) {
    try {
      return $this->chatWithResponsesApi($model, $messages, $temperature, $max_tokens, $context_extra, $stream_response);
    }
    catch (\Exception $e) {
      watchdog('ai_provider_openai', 'Chat error: @message', ['@message' => $e->getMessage()], WATCHDOG_ERROR);
      throw $e;
    }
  }

  /**
   * {@inheritdoc}
   */
  public function images(string $model, string $prompt, string $size, string $response_format, string $quality = 'standard', string $style = 'natural', ?string $output_format = NULL) {
    try {
      $payload = [
        'model' => $model,
        'prompt' => $prompt,
        'size' => AIImageHelper::openAiSize($model, $size),
      ];
      // Only DALL-E accepts response_format; gpt-image models always return
      // b64_json and reject the parameter with a 400.
      if (str_starts_with($model, 'dall-e')) {
        $payload['response_format'] = $response_format;
      }
      if ($model === 'dall-e-3') {
        $payload['quality'] = $quality;
        $payload['style'] = $style;
      }
      if (!empty($output_format)) {
        $payload['output_format'] = $output_format;
      }

      // Image generation regularly takes longer than 30 seconds.
      return $this->makeRequest($this->baseUrl . '/images/generations', $payload, [], 'POST', 300);
    }
    catch (\Exception $e) {
      watchdog('ai_provider_openai', 'Images error: @message', ['@message' => $e->getMessage()], WATCHDOG_ERROR);
      throw $e;
    }
  }

  /**
   * {@inheritdoc}
   */
  public function textToSpeech(string $model, string $input, string $voice, string $response_format) {
    try {
      return $this->requestRaw($this->baseUrl . '/audio/speech', [
        'model' => $model,
        'input' => $input,
        'voice' => $voice,
        'response_format' => $response_format,
      ], [], 'POST', 300);
    }
    catch (\Exception $e) {
      watchdog('ai_provider_openai', 'TTS error: @message', ['@message' => $e->getMessage()], WATCHDOG_ERROR);
      throw $e;
    }
  }

  /**
   * {@inheritdoc}
   */
  public function speechToText(string $model, string $file, string $task = 'transcribe', $temperature = 0.4, string $response_format = 'verbose_json') {
    if (!in_array($task, ['transcribe', 'translate'], TRUE)) {
      throw new \InvalidArgumentException('Task must be transcribe or translate.');
    }

    // The gpt-4o transcribe models accept only json/text and have no
    // translations endpoint; only whisper-1 supports both.
    $is_whisper = strpos($model, 'whisper-') === 0;
    if ($task === 'translate' && !$is_whisper) {
      throw new \InvalidArgumentException('Translation is only supported by whisper models.');
    }
    if (!$is_whisper && !in_array($response_format, ['json', 'text'], TRUE)) {
      $response_format = 'json';
    }

    try {
      $endpoint = ($task === 'translate') ? '/audio/translations' : '/audio/transcriptions';
      $result = $this->makeMultipartRequest($this->baseUrl . $endpoint, [
        'model' => $model,
        'file' => ['path' => $file, 'name' => 'file'],
        'temperature' => (float) $temperature,
        'response_format' => $response_format,
      ], 300);

      return $result['text'] ?? '';
    }
    catch (\Exception $e) {
      watchdog('ai_provider_openai', 'STT error: @message', ['@message' => $e->getMessage()], WATCHDOG_ERROR);
      throw $e;
    }
  }

  /**
   * {@inheritdoc}
   */
  public function decide(string $input, array $questions, string $model = '', array $context_extra = []): array {
    if (empty($questions)) {
      return [];
    }
    $decision_models = $this->getModelsByCapability('decision');
    if ($model === '') {
      $model = (string) array_key_first($decision_models);
    }
    // Models added by manual override answer through chat emulation.
    if (!isset($decision_models[$model])) {
      return parent::decide($input, $questions, $model, $context_extra);
    }

    [$question_map, $meta] = AIDecisionHelper::buildQuestions($questions);
    [$state, $assets] = AIDecisionHelper::buildState($input, (array) ($context_extra['images'] ?? []));
    $response = $this->makeRequest($this->baseUrl . '/decisions', [
      'model' => $model,
      'input' => $this->buildDecisionInput($state, $assets),
      'questions' => $this->buildDecisionQuestions($question_map),
    ], [], 'POST', 30);
    $this->captureProviderUsage($response);
    return AIDecisionHelper::parseAnswers(['answers' => $this->mapDecisionAnswers($response)], $meta);
  }

  /**
   * Convert helper state and image assets to Decisions API input.
   */
  protected function buildDecisionInput($state, array $assets) {
    if (!$assets) {
      return $state;
    }
    $content = [];
    foreach ($state as $name => $value) {
      if (!isset($assets[$value])) {
        $content[] = ['type' => 'input_text', 'text' => $value];
        continue;
      }
      $mime = $assets[$value]['format'] === 'png' ? 'image/png' : 'image/jpeg';
      // Prompts refer to images by name in backticks.
      $content[] = ['type' => 'input_text', 'text' => 'Image `' . $name . '`:'];
      $content[] = ['type' => 'input_image', 'image_url' => 'data:' . $mime . ';base64,' . $assets[$value]['data_base64']];
    }
    return [['role' => 'user', 'content' => $content]];
  }

  /**
   * Convert helper questions to Decisions API questions.
   */
  protected function buildDecisionQuestions(array $question_map): array {
    $result = [];
    foreach ($question_map as $id => $question) {
      $item = ['name' => (string) $id, 'instructions' => $question['instructions']];
      if ($question['type'] === 'noul') {
        $item['type'] = 'predicate';
      }
      elseif ($question['type'] === 'choice') {
        $item['type'] = 'choice';
        foreach ($question['criteria'] as $value => $description) {
          $item['choices'][] = ['value' => (string) $value, 'description' => $description];
        }
      }
      elseif ($question['type'] === 'score') {
        $item['type'] = 'score';
        foreach ($question['criteria'] as $label) {
          $item['levels'][] = ['label' => $label];
        }
      }
      else {
        throw new \InvalidArgumentException('OpenAI decisions do not support ' . $question['type'] . ' questions.');
      }
      $result[] = $item;
    }
    return $result;
  }

  /**
   * Key Decisions API answers the way AIDecisionHelper::parseAnswers() reads.
   *
   * Refused questions are left out, so parsing reports them as missing.
   */
  protected function mapDecisionAnswers(array $response): array {
    $answers = [];
    foreach ((array) ($response['answers'] ?? []) as $answer) {
      if (!isset($answer['name'], $answer['type']) || $answer['type'] === 'refusal') {
        continue;
      }
      if ($answer['type'] === 'predicate') {
        if (isset($answer['probability'])) {
          $answers[$answer['name']] = ['noul' => $answer['probability']];
        }
        continue;
      }
      $answer['probabilities'] = array_column((array) ($answer['probabilities'] ?? []), 'probability', 'value');
      $answers[$answer['name']] = $answer;
    }
    return $answers;
  }

  /**
   * {@inheritdoc}
   */
  public function moderation(string $input, string $model = 'omni-moderation-latest'): array {
    try {
      return $this->makeRequest($this->baseUrl . '/moderations', [
        'model' => $model,
        'input' => trim($input),
      ]);
    }
    catch (\Exception $e) {
      watchdog('ai_provider_openai', 'Moderation error: @message', ['@message' => $e->getMessage()], WATCHDOG_ERROR);
      throw $e;
    }
  }

  /**
   * {@inheritdoc}
   */
  public function embedding(string $input, string $model, bool $log = TRUE): array {
    try {
      $result = $this->makeRequest($this->baseUrl . '/embeddings', [
        'model' => $model,
        'input' => $input,
      ]);
      return $result['data'][0]['embedding'] ?? [];
    }
    catch (\Exception $e) {
      if ($log) {
        watchdog('ai_provider_openai', 'Embedding error: @message', ['@message' => $e->getMessage()], WATCHDOG_ERROR);
      }
      throw $e;
    }
  }

  /**
   * {@inheritdoc}
   */
  public function chatWithTools(string $model, array $messages, array $tools, $temperature, $max_tokens = 1024, string $tool_choice = 'auto', array $context_extra = []): array {
    try {
      return $this->chatWithToolsResponsesApi($model, $messages, $tools, $temperature, $max_tokens, $tool_choice, $context_extra);
    }
    catch (\Exception $e) {
      watchdog('ai_provider_openai', 'chatWithTools error: @message', ['@message' => $e->getMessage()], WATCHDOG_ERROR);
      throw $e;
    }
  }

  /**
   * Handle tool calling using the Responses API for newer models.
   */
  protected function chatWithToolsResponsesApi(string $model, array $messages, array $tools, $temperature, $max_tokens, string $tool_choice, array $context_extra = []): array {
    [$input_items, $instructions] = $this->toResponsesToolItemsAndInstructions($messages);
    $effort = $context_extra['reasoning_effort'] ?? 'low';
    $payload = [
      'model' => $model,
      'input' => $input_items,
      'instructions' => $instructions,
      'tools' => $this->normalizeResponsesTools($tools),
      'tool_choice' => $tool_choice,
      'temperature' => (float) $temperature,
      'reasoning' => ['effort' => $effort],
      'max_output_tokens' => max((int) $max_tokens, 512),
    ];
    if ($format = $this->responsesTextFormat($context_extra)) {
      $payload['text'] = ['format' => $format];
    }
    $payload = $this->sanitizeResponsesPayload($payload);

    $result = $this->postResponses($model, $payload);
    return $this->normalizeResponsesToolResponse($result);
  }

  /**
   * {@inheritdoc}
   *
   * Reasoning models refuse temperature and top_p; older models refuse
   * reasoning.
   */
  protected function optionalParams(): array {
    return ['temperature', 'top_p', 'reasoning'];
  }

  /**
   * {@inheritdoc}
   *
   * OpenAI names the refused param in the error body, so read it from there
   * instead of matching the message text.
   */
  protected function rejectedParam(string $message, array $payload): ?string {
    if (!preg_match('/API error \(400\)/', $message)) {
      return NULL;
    }
    $json = strstr($message, '{');
    $data = $json !== FALSE ? json_decode($json, TRUE) : NULL;
    $error = is_array($data['error'] ?? NULL) ? $data['error'] : [];
    $code = (string) ($error['code'] ?? '');
    $text = (string) ($error['message'] ?? '');
    if (!in_array($code, ['unsupported_parameter', 'unsupported_value'], TRUE) && !preg_match('/^Unsupported (parameter|value)/i', $text)) {
      return NULL;
    }
    $param = strtok((string) ($error['param'] ?? ''), '.[');
    if ($param === FALSE || !in_array($param, $this->optionalParams(), TRUE) || !array_key_exists($param, $payload)) {
      return NULL;
    }
    return $param;
  }

  /**
   * POST to /responses, dropping optional params the model rejects.
   */
  protected function postResponses(string $model, array $payload): array {
    return $this->sendDroppingRejectedParams($model, $payload, function (array $payload) {
      return $this->makeRequest($this->baseUrl . '/responses', $payload, [], 'POST', 300);
    });
  }

  /**
   * Map structured-output options to the Responses API text.format shape.
   *
   * Same precedence as the Chat Completions path: response_format, then
   * json_schema, then json_mode.
   */
  protected function responsesTextFormat(array $context_extra): ?array {
    if (!empty($context_extra['response_format']) && is_array($context_extra['response_format'])) {
      $format = $context_extra['response_format'];
      // Chat Completions nests the schema under json_schema; Responses
      // flattens it into the format object.
      if (($format['type'] ?? '') === 'json_schema' && isset($format['json_schema']) && is_array($format['json_schema'])) {
        return ['type' => 'json_schema'] + $format['json_schema'];
      }
      return $format;
    }
    if (!empty($context_extra['json_schema'])) {
      return [
        'type' => 'json_schema',
        'name' => $context_extra['json_schema_name'] ?? 'response',
        'strict' => TRUE,
        'schema' => $context_extra['json_schema'],
      ];
    }
    if (!empty($context_extra['json_mode'])) {
      return ['type' => 'json_object'];
    }
    return NULL;
  }

  protected function chatWithResponsesApi(string $model, array $messages, $temperature, $max_tokens, array $context_extra = [], bool $stream_response = FALSE) {
    [$input_items, $instructions] = $this->toResponsesItemsAndInstructions($messages);
    $effort = $context_extra['reasoning_effort'] ?? 'low';
    $payload = [
      'model' => $model,
      'input' => $input_items,
      'instructions' => $instructions,
      'temperature' => (float) $temperature,
      'reasoning' => ['effort' => $effort],
      'max_output_tokens' => max((int) $max_tokens, 512),
    ];
    if ($format = $this->responsesTextFormat($context_extra)) {
      $payload['text'] = ['format' => $format];
    }
    $payload = $this->sanitizeResponsesPayload($payload);

    if ($stream_response) {
      $payload = $this->withoutRejectedParams($model, $payload);
      $payload['stream'] = TRUE;
      return $this->buildStreamingResponse($this->baseUrl . '/responses', [
        'method' => 'POST',
        'headers' => array_merge([
          'Accept' => 'text/event-stream',
          'Content-Type' => 'application/json',
        ], $this->getDefaultHeaders()),
        'data' => json_encode($payload),
        'timeout' => 300,
      ], function ($data) {
        return ($data['type'] ?? '') === 'response.output_text.delta' ? (string) ($data['delta'] ?? '') : '';
      }, $this->streamRetryDroppingRejectedParams($model, $payload));
    }

    $result = $this->postResponses($model, $payload);
    return $this->collapseOutputParts($result);
  }

  protected function toResponsesItemsAndInstructions(array $messages): array {
    $input_items = [];
    $instructions = '';

    foreach ($messages as $message) {
      $role = strtolower($message['role'] ?? 'user');
      $content = $message['content'] ?? '';

      if ($role === 'system') {
        $instructions .= is_string($content) ? trim($content) . "\n" : '';
        continue;
      }

      $content_parts = [];
      if (is_string($content)) {
        $content_parts[] = [
          'type' => ($role === 'assistant') ? 'output_text' : 'input_text',
          'text' => $content,
        ];
      }
      elseif (is_array($content)) {
        foreach ($content as $item) {
          if (is_string($item)) {
            $content_parts[] = [
              'type' => ($role === 'assistant') ? 'output_text' : 'input_text',
              'text' => $item,
            ];
          }
          elseif (is_array($item) && ($item['type'] ?? '') === 'text' && isset($item['text'])) {
            $content_parts[] = [
              'type' => ($role === 'assistant') ? 'output_text' : 'input_text',
              'text' => (string) $item['text'],
            ];
          }
          elseif (is_array($item) && ($item['type'] ?? '') === 'image_url' && isset($item['image_url']) && $role !== 'assistant') {
            $image_url = $this->normalizeResponsesImageUrl($item['image_url']);
            if ($image_url !== NULL) {
              $content_parts[] = [
                'type' => 'input_image',
                'image_url' => $image_url,
              ];
            }
          }
          elseif (is_array($item) && ($item['type'] ?? '') === 'input_image' && isset($item['image_url']) && $role !== 'assistant') {
            $image_url = $this->normalizeResponsesImageUrl($item['image_url']);
            if ($image_url !== NULL) {
              $content_parts[] = [
                'type' => 'input_image',
                'image_url' => $image_url,
              ];
            }
          }
        }
      }

      if (empty($content_parts)) {
        $content_parts[] = [
          'type' => ($role === 'assistant') ? 'output_text' : 'input_text',
          'text' => '',
        ];
      }

      $input_items[] = [
        'role' => $role,
        'content' => $content_parts,
      ];
    }

    return [$input_items, trim($instructions)];
  }

  /**
   * Convert tool-loop chat messages into Responses API input items.
   */
  protected function toResponsesToolItemsAndInstructions(array $messages): array {
    $input_items = [];
    $instructions = '';

    foreach ($messages as $message) {
      $role = strtolower($message['role'] ?? 'user');
      $content = $message['content'] ?? '';

      if ($role === 'system') {
        if (is_string($content)) {
          $instructions .= trim($content) . "\n";
        }
        continue;
      }

      if ($role === 'assistant') {
        $assistant_text = '';
        if (is_string($content)) {
          $assistant_text = $content;
        }
        elseif (is_array($content)) {
          foreach ($content as $item) {
            if (is_string($item)) {
              $assistant_text .= $item;
            }
            elseif (is_array($item) && isset($item['text'])) {
              $assistant_text .= (string) $item['text'];
            }
          }
        }

        if (trim($assistant_text) !== '') {
          $input_items[] = [
            'role' => 'assistant',
            'content' => [
              ['type' => 'output_text', 'text' => $assistant_text],
            ],
          ];
        }

        if (!empty($message['tool_calls']) && is_array($message['tool_calls'])) {
          foreach ($message['tool_calls'] as $tool_call) {
            $function = !empty($tool_call['function']) && is_array($tool_call['function']) ? $tool_call['function'] : [];
            $arguments = isset($function['arguments']) ? $function['arguments'] : '{}';
            if (is_array($arguments)) {
              $arguments = json_encode($arguments);
            }
            $input_items[] = [
              'type' => 'function_call',
              'call_id' => !empty($tool_call['id']) ? (string) $tool_call['id'] : '',
              'name' => !empty($function['name']) ? (string) $function['name'] : '',
              'arguments' => is_string($arguments) ? $arguments : '{}',
            ];
          }
        }
        continue;
      }

      if ($role === 'tool') {
        $output = is_string($content) ? $content : json_encode($content);
        $input_items[] = [
          'type' => 'function_call_output',
          'call_id' => !empty($message['tool_call_id']) ? (string) $message['tool_call_id'] : '',
          'output' => $output === FALSE ? '' : (string) $output,
        ];
        continue;
      }

      $content_parts = [];
      if (is_string($content)) {
        $content_parts[] = [
          'type' => 'input_text',
          'text' => $content,
        ];
      }
      elseif (is_array($content)) {
        foreach ($content as $item) {
          if (is_string($item)) {
            $content_parts[] = [
              'type' => 'input_text',
              'text' => $item,
            ];
          }
          elseif (is_array($item) && ($item['type'] ?? '') === 'text' && isset($item['text'])) {
            $content_parts[] = [
              'type' => 'input_text',
              'text' => (string) $item['text'],
            ];
          }
          elseif (is_array($item) && ($item['type'] ?? '') === 'image_url' && isset($item['image_url'])) {
            $image_url = $this->normalizeResponsesImageUrl($item['image_url']);
            if ($image_url !== NULL) {
              $content_parts[] = [
                'type' => 'input_image',
                'image_url' => $image_url,
              ];
            }
          }
          elseif (is_array($item) && ($item['type'] ?? '') === 'input_image' && isset($item['image_url'])) {
            $image_url = $this->normalizeResponsesImageUrl($item['image_url']);
            if ($image_url !== NULL) {
              $content_parts[] = [
                'type' => 'input_image',
                'image_url' => $image_url,
              ];
            }
          }
        }
      }

      $input_items[] = [
        'role' => $role,
        'content' => $content_parts ?: [['type' => 'input_text', 'text' => '']],
      ];
    }

    return [$input_items, trim($instructions)];
  }

  protected function sanitizeResponsesPayload(array $payload): array {
    if (empty($payload['input']) || !is_array($payload['input'])) {
      return $payload;
    }

    foreach ($payload['input'] as &$input_item) {
      $item_type = $input_item['type'] ?? '';
      if (in_array($item_type, ['function_call', 'function_call_output'], TRUE)) {
        continue;
      }

      $role = strtolower($input_item['role'] ?? 'user');
      $content = is_array($input_item['content'] ?? NULL) ? $input_item['content'] : [];
      $normalized_parts = [];

      foreach ($content as $part) {
        if (is_string($part)) {
          $part = [
            'type' => ($role === 'assistant') ? 'output_text' : 'input_text',
            'text' => $part,
          ];
        }
        if (!is_array($part)) {
          continue;
        }

        $type = $part['type'] ?? NULL;
        if ($role === 'assistant' && in_array($type, ['output_text', 'input_text', 'text'], TRUE) && isset($part['text'])) {
          $normalized_parts[] = ['type' => 'output_text', 'text' => (string) $part['text']];
        }
        elseif ($role !== 'assistant' && in_array($type, ['input_text', 'text'], TRUE) && isset($part['text'])) {
          $normalized_parts[] = ['type' => 'input_text', 'text' => (string) $part['text']];
        }
        elseif ($role !== 'assistant' && in_array($type, ['image_url', 'input_image'], TRUE) && isset($part['image_url'])) {
          $image_url = $this->normalizeResponsesImageUrl($part['image_url']);
          if ($image_url !== NULL) {
            $normalized_parts[] = ['type' => 'input_image', 'image_url' => $image_url];
          }
        }
      }

      $input_item['content'] = $normalized_parts ?: [
        ['type' => $role === 'assistant' ? 'output_text' : 'input_text', 'text' => ''],
      ];
    }

    return $payload;
  }

  /**
   * Convert shared tool definitions into Responses API tool definitions.
   */
  protected function normalizeResponsesTools(array $tools): array {
    $normalized = [];
    foreach ($tools as $tool) {
      if (!is_array($tool)) {
        continue;
      }
      if (($tool['type'] ?? '') !== 'function') {
        $normalized[] = $tool;
        continue;
      }
      $function = !empty($tool['function']) && is_array($tool['function']) ? $tool['function'] : [];
      $normalized[] = [
        'type' => 'function',
        'name' => !empty($function['name']) ? (string) $function['name'] : '',
        'description' => !empty($function['description']) ? (string) $function['description'] : '',
        'parameters' => !empty($function['parameters']) ? $function['parameters'] : new stdClass(),
      ];
    }
    return $normalized;
  }

  protected function collapseOutputParts(array $result): string {
    if (!empty($result['output_text'])) {
      return trim((string) $result['output_text']);
    }

    $output_text = '';
    foreach ($result['output'] ?? [] as $output_item) {
      foreach ($output_item['content'] ?? [] as $content_part) {
        if (isset($content_part['text']) && is_string($content_part['text'])) {
          $output_text .= $content_part['text'];
        }
      }
    }

    return trim($output_text);
  }

  /**
   * Normalize legacy image_url payloads for Responses API.
   */
  protected function normalizeResponsesImageUrl($image_url) {
    if (is_string($image_url) && $image_url !== '') {
      return $image_url;
    }

    if (is_array($image_url) && !empty($image_url['url']) && is_string($image_url['url'])) {
      return $image_url['url'];
    }

    return NULL;
  }

  /**
   * Normalize a Responses API tool-call result into the common shape.
   */
  protected function normalizeResponsesToolResponse(array $result): array {
    $tool_calls = [];
    foreach ($result['output'] ?? [] as $item) {
      if (($item['type'] ?? '') !== 'function_call') {
        continue;
      }
      $arguments = $item['arguments'] ?? '{}';
      if (is_string($arguments)) {
        $arguments = json_decode($arguments, TRUE) ?: [];
      }
      $tool_calls[] = [
        'id' => !empty($item['call_id']) ? (string) $item['call_id'] : (!empty($item['id']) ? (string) $item['id'] : ''),
        'name' => !empty($item['name']) ? (string) $item['name'] : '',
        'arguments' => is_array($arguments) ? $arguments : [],
      ];
    }

    return [
      'finish_reason' => !empty($tool_calls) ? 'tool_calls' : 'stop',
      'content' => $this->collapseOutputParts($result),
      'tool_calls' => $tool_calls,
      'raw' => $result,
    ];
  }

}
