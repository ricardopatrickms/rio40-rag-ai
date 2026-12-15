<?php
// Gera tests/fixtures/legacy_payloads_etapa7.json rodando o código antigo do
// Laravel com Http::fake: o corpo capturado é o que o caminho antigo manda ao
// Gemini nas cinco funcionalidades da etapa 7. Entradas sintéticas. Rodar no
// Mac, a partir do wink-crm-api:
//   php ../wink-crm-ai/tests/fixtures/gerar_legacy_payloads_etapa7.php \
//       ../wink-crm-ai/tests/fixtures/legacy_payloads_etapa7.json
//
// Diferenças conhecidas, por contrato (contratos-etapa-7.md §3): o telefone
// não sai do Laravel. Na sugestão, o antigo roda com telefone nulo (o texto
// fica igual ao do serviço). No chat, a linha do contato do antigo é trocada
// aqui pela do serviço: `Contato atual: {nome ou "sem nome"}. Status: {status}.`

use App\Http\Controllers\AgentTrainingController;
use App\Http\Controllers\AiChatController;
use App\Models\Agent;
use App\Models\Person;
use App\Models\Workspace;
use App\Services\Ai\AgentReviewer;
use App\Services\Ai\AiUsageRecorder;
use App\Services\Ai\Assistant\AssistantChat;
use App\Services\Ai\GeminiService;
use App\Support\CurrentWorkspace;
use Illuminate\Http\Request;
use Illuminate\Support\Facades\Http;

$root = '/Users/ricardo/Projetos/wink-crm-api';
require $root.'/vendor/autoload.php';
$app = require $root.'/bootstrap/app.php';
$app->make(Illuminate\Contracts\Console\Kernel::class)->bootstrap();

$captured = [];
$nextText = 'ok';
Http::fake(function ($request) use (&$captured, &$nextText) {
    $captured[] = json_decode($request->body(), true);

    return Http::response(['candidates' => [['content' => ['parts' => [['text' => $nextText]]]]]]);
});

$usage = new class(app(CurrentWorkspace::class)) extends AiUsageRecorder
{
    public function log(string $systemPrompt, array $contents, ?array $response, ?string $model, int $durationMs, ?string $error = null): void {}

    public function record(array $usageMetadata, ?string $model = null): void {}
};
$gemini = new GeminiService('fake-key', 'gemini-3.5-flash-lite', 'https://gemini.test/v1beta', $usage);
app()->instance(GeminiService::class, $gemini);
app()->instance(AiUsageRecorder::class, $usage);
// O desvio (StatelessAi) sempre no caminho antigo aqui.
$stateless = Mockery::mock(\App\Services\AiGateway\Stateless\StatelessAi::class);
$stateless->shouldReceive('run')->andReturnUsing(fn (...$args) => $args[4]());
app()->instance(\App\Services\AiGateway\Stateless\StatelessAi::class, $stateless);
$ws = Mockery::mock(CurrentWorkspace::class);
$ws->shouldReceive('getOrFail')->andReturn((new Workspace)->forceFill(['id' => 7, 'name' => 'Escola Exemplo']));
$ws->shouldReceive('get')->andReturn((new Workspace)->forceFill(['id' => 7, 'name' => 'Escola Exemplo']));
app()->instance(CurrentWorkspace::class, $ws);

$cases = [];
$take = function (string $feature, string $case, array $input) use (&$captured, &$cases) {
    $cases[] = ['feature' => $feature, 'case' => $case, 'input' => $input, 'payload' => array_pop($captured)];
    $captured = [];
};

$materiais = [
    ['title' => 'Preços', 'category' => 'Comercial', 'content' => "Curso regular: R$ 290/mês.\nMatrícula grátis."],
    ['title' => 'Horários', 'category' => null, 'content' => 'Seg a sex, 8h às 21h.'],
    ['title' => 'Zero', 'category' => '0', 'content' => 'Categoria "0" conta como vazia no PHP.'],
];

// 1. Copiloto: chat (buildSystemPrompt é privado; chamado por reflexão)
$controller = app(AiChatController::class);
$build = (new ReflectionClass($controller))->getMethod('buildSystemPrompt');
$chatCases = [
    'completo' => [
        'person' => ['profile_name' => 'Carla Souza', 'phone_number' => '+5511988887777', 'status' => 'espera'],
        'data' => [
            'company_sections' => ["SOBRE A NOSSA EMPRESA:\nEscola de inglês.", "SOBRE A EMPRESA DO LEAD:\nPadaria."],
            'triage_script' => 'Pergunte o objetivo e o nível.',
            'materials' => $materiais,
            'knowledge_mode' => 'full',
            'contact' => ['name' => 'Carla Souza', 'status' => 'espera'],
            'conversation' => [['who' => 'Lead', 'text' => 'quanto custa?'], ['who' => 'Atendente', 'text' => 'A partir de R$ 290.']],
            'history' => [['role' => 'user', 'text' => 'O que ela quer?'], ['role' => 'assistant', 'text' => 'Saber o preço.']],
            'message' => 'Sugira uma resposta.',
        ],
    ],
    'minimo_sem_nome' => [
        'person' => ['profile_name' => null, 'phone_number' => '+5511900000000', 'status' => 'finalizado'],
        'data' => [
            'company_sections' => [],
            'triage_script' => null,
            'materials' => [],
            'knowledge_mode' => 'rag',
            'contact' => ['name' => null, 'status' => 'finalizado'],
            'conversation' => [],
            'history' => [],
            'message' => 'Resuma.',
        ],
    ],
];
foreach ($chatCases as $case => $c) {
    $person = (new Person)->forceFill($c['person']);
    $system = $build->invoke($controller, $person, $c['data']);
    $legacyLine = 'Contato atual: '.($person->profile_name ?: $person->phone_number)." ({$person->phone_number}). Status: {$person->status}.";
    $newLine = 'Contato atual: '.($c['data']['contact']['name'] ?: 'sem nome').". Status: {$c['data']['contact']['status']}.";
    if (! str_contains($system, $legacyLine)) {
        throw new RuntimeException('linha do contato do chat mudou no Laravel');
    }
    $system = str_replace($legacyLine, $newLine, $system);
    $messages = [...$c['data']['history'], ['role' => 'user', 'text' => $c['data']['message']]];
    $gemini->generate($system, $messages);
    $take('copilot_chat', $case, $c['data']);
}

// 2. Copiloto: sugestão (renderSuggestPrompt estático, telefone nulo)
$sit = fn (array $o = []) => $o + [
    'queue_label' => 'em espera — respondeu e aguarda um atendente assumir',
    'since_label' => 'há 5 minutos',
    'hot' => true,
    'attending' => false,
    'has_conversation' => true,
    'last_is_ours' => false,
    'minutes_since_ours' => null,
];
$base = [
    'company_ours' => "SOBRE A NOSSA EMPRESA:\nEscola de inglês.",
    'company_theirs' => "SOBRE A EMPRESA DO LEAD:\nPadaria.",
    'lead_references' => "REFERÊNCIAS DO LEAD:\n- Anúncio de inglês",
    'triage_script' => 'Pergunte o objetivo.',
    'materials' => $materiais,
    'knowledge_mode' => 'full',
    'contact' => ['name' => 'Carla Souza', 'first_name' => 'Carla', 'status' => 'espera', 'is_customer' => true],
    'orders' => ['- 05/12/2026 · R$ 199,90 · Perfume x1'],
    'pipeline' => ['- Vendas: Proposta'],
    'summary' => 'Cliente quer aula experimental.',
    'conversation' => "[05/12 10:00] Cliente: oi\n[05/12 10:01] Nós: olá",
    'situation' => $sit(),
    'previous' => ['  Quer marcar uma aula?  ', str_repeat('Texto longo de sugestão anterior. ', 20)],
];
$suggestCases = [
    'completo_quente' => $base,
    'atendendo_frio' => ['situation' => $sit(['hot' => false, 'attending' => true, 'since_label' => 'há 3 dias'])] + $base,
    'conversa_antiga' => ['situation' => $sit(['hot' => false]), 'previous' => []] + $base,
    'sem_conversa_sem_nome' => [
        'company_ours' => null, 'company_theirs' => null, 'lead_references' => null, 'triage_script' => null,
        'materials' => [], 'knowledge_mode' => 'rag',
        'contact' => ['name' => null, 'first_name' => null, 'status' => 'novo', 'is_customer' => false],
        'orders' => [], 'pipeline' => [], 'summary' => null, 'conversation' => '',
        'situation' => $sit(['has_conversation' => false, 'hot' => false, 'since_label' => 'nunca']),
        'previous' => [],
    ],
    'resumo_sem_mensagens_nossa_ha_minutos' => ['conversation' => '', 'situation' => $sit(['last_is_ours' => true, 'minutes_since_ours' => 42])] + $base,
    'ultima_nossa_ha_horas' => ['summary' => null, 'situation' => $sit(['last_is_ours' => true, 'minutes_since_ours' => 185])] + $base,
    'ultima_nossa_sem_minutos' => ['situation' => $sit(['last_is_ours' => true, 'minutes_since_ours' => null])] + $base,
];
foreach ($suggestCases as $case => $d) {
    $prompt = AiChatController::renderSuggestPrompt($d, null);
    $gemini->generate($prompt['system'], [['role' => 'user', 'text' => $prompt['user']]]);
    $take('copilot_suggest', $case, $d);
}

// 3. Revisão de conversa
$nextText = '{"veredito": "ok", "nota": 4, "achados": []}';
$reviewer = new AgentReviewer($gemini);
$reviewCases = [
    'completo' => [
        'agent' => [
            'name' => 'Sofia',
            'objective' => 'Agendar aula experimental.',
            'script' => "Você é a Sofia.\nSeja breve.",
            'collect_fields' => [['label' => 'Nome', 'required' => true], ['label' => 'Nível', 'required' => false]],
            'qualify_criteria' => 'Quer aprender inglês.',
        ],
        'materials' => [['id' => 10, 'title' => 'Preços', 'category' => 'Comercial', 'content' => 'R$ 290.'], ['id' => 11, 'title' => 'Endereço', 'category' => null, 'content' => 'Rua X.']],
        'trained' => [['id' => 12, 'title' => 'cliente pede preço', 'content' => 'Pergunte o objetivo.']],
        'avoid' => ['- (já sugerido, aguardando decisão) [orientacao] Preço', '- (a equipe DESCARTOU, não quer isso) [roteiro] Tom'],
        'transcript' => "CONVERSA COM: Carla\n\nMENSAGENS NOVAS (analise estas):\n[05/12 10:00] CLIENTE: oi",
        'max_findings' => 4,
    ],
    'vazio' => [
        'agent' => ['name' => 'Bot', 'objective' => null, 'script' => null, 'collect_fields' => [], 'qualify_criteria' => null],
        'materials' => [],
        'trained' => [],
        'avoid' => [],
        'transcript' => 'CONVERSA COM: +5511',
        'max_findings' => 2,
    ],
];
foreach ($reviewCases as $case => $d) {
    $gemini->generateStructured(AgentReviewer::renderSystemPrompt($d, $d['max_findings']), [['role' => 'user', 'text' => $d['transcript']]], $reviewer->schema(), 8192);
    $take('review', $case, $d);
}

// 4. Interpretação do treino (o controlador de verdade)
$nextText = '{"gatilho": "g", "tipo": "fala", "orientacao": "o"}';
$training = app(AgentTrainingController::class);
$agent = (new Agent)->forceFill(['id' => 3]);
$trainCases = [
    'completo' => ['observation' => 'Foi longo demais.', 'question' => 'quanto custa?', 'reply' => 'Custa R$ 290 e...', 'before' => 'Qual seu objetivo?'],
    'so_observacao' => ['observation' => 'Gostei.', 'question' => null, 'reply' => null, 'before' => null],
    'zero_conta_vazio' => ['observation' => 'Ok', 'question' => '0', 'reply' => 'resposta', 'before' => null],
];
foreach ($trainCases as $case => $d) {
    $training->interpret(Request::create('/x', 'POST', array_filter($d, fn ($v) => $v !== null)), $agent, $gemini);
    $take('training_interpret', $case, $d);
}

// 5. Assistente (primeira rodada)
$nextText = 'ok';
$decls = [
    ['name' => 'list_pipelines', 'description' => 'Lista os funis.', 'parameters' => ['type' => 'object', 'properties' => ['limit' => ['type' => 'integer']]]],
    ['name' => 'search_people', 'description' => 'Busca pessoas.', 'parameters' => ['type' => 'object', 'properties' => ['query' => ['type' => 'string']], 'required' => ['query']]],
];
$contents = [
    ['role' => 'user', 'parts' => [['text' => 'oi']]],
    ['role' => 'model', 'parts' => [['text' => 'Olá!']]],
    ['role' => 'user', 'parts' => [['text' => 'quais funis eu tenho?']]],
];
$assistantCases = [
    'com_empresa_e_prospeccao' => ['workspace_name' => 'Escola Exemplo', 'company_ours' => "SOBRE A NOSSA EMPRESA:\nEscola.", 'can_prospect' => true],
    'sem_empresa_sem_nome' => ['workspace_name' => null, 'company_ours' => null, 'can_prospect' => false],
    'nome_vazio' => ['workspace_name' => '', 'company_ours' => '', 'can_prospect' => false],
];
foreach ($assistantCases as $case => $v) {
    $gemini->generateWithTools(AssistantChat::renderSystemPrompt($v), $contents, $decls);
    $take('assistant', $case, ['prompt_vars' => $v, 'tools' => $decls, 'contents' => $contents]);
}

file_put_contents($argv[1], json_encode($cases, JSON_PRETTY_PRINT | JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES | JSON_PRESERVE_ZERO_FRACTION)."\n");
echo count($cases)." casos\n";
foreach ($cases as $c) {
    if ($c['payload'] === null) {
        echo "SEM PAYLOAD: {$c['feature']} {$c['case']}\n";
    }
}
