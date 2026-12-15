<?php
// Gera tests/fixtures/legacy_payloads.json rodando o código antigo do
// Laravel com Http::fake: o corpo capturado é o que o caminho antigo manda ao
// Gemini. Entradas sintéticas. Rodar no Mac, a partir do wink-crm-api:
//   php ../wink-crm-ai/tests/fixtures/gerar_legacy_payloads.php \
//       ../wink-crm-ai/tests/fixtures/legacy_payloads.json

use App\Models\Flow;
use App\Models\FlowStep;
use App\Models\Lead;
use App\Models\Message;
use App\Models\Person;
use App\Services\Ai\AiUsageRecorder;
use App\Services\Ai\CompanyContext;
use App\Services\Ai\ContactMemory;
use App\Services\Ai\GeminiService;
use App\Services\Ai\KnowledgeSummarizer;
use App\Services\Campaigns\FlowStepComposer;
use App\Services\Flows\FlowBranchResolver;
use Illuminate\Support\Carbon;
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

$usage = new class(app(\App\Support\CurrentWorkspace::class)) extends AiUsageRecorder
{
    public function log(string $systemPrompt, array $contents, ?array $response, ?string $model, int $durationMs, ?string $error = null): void {}

    public function record(array $usageMetadata, ?string $model = null): void {}
};
$gemini = new GeminiService('fake-key', 'gemini-3.5-flash-lite', 'https://gemini.test/v1beta', $usage);
app()->instance(GeminiService::class, $gemini);
// O desvio da etapa 3 (StatelessAi) sempre no caminho antigo aqui.
$stateless = Mockery::mock(\App\Services\AiGateway\Stateless\StatelessAi::class);
$stateless->shouldReceive('run')->andReturnUsing(fn (...$args) => $args[4]());
app()->instance(\App\Services\AiGateway\Stateless\StatelessAi::class, $stateless);

$cases = [];
$take = function (string $feature, string $case, array $input) use (&$captured, &$cases) {
    $cases[] = ['feature' => $feature, 'case' => $case, 'input' => $input, 'payload' => array_pop($captured)];
    $captured = [];
};

// 1. Transcrição
$audio = "OggS\x00\x02 áudio sintético \xff\xfe";
$gemini->transcribeAudio($audio, 'audio/ogg; codecs=opus');
$take('transcription', 'ogg_com_codec', ['audio_base64' => base64_encode($audio), 'mime_type' => 'audio/ogg']);

// 2. Descrição
$png = "\x89PNG\r\n\x1a\n imagem sintética";
$gemini->describeFile($png, 'image/png');
$take('file_description', 'png', ['file_base64' => base64_encode($png), 'mime_type' => 'image/png']);

// 3. Resumo de empresa
$ks = new KnowledgeSummarizer($gemini);
$texto = "  Somos a Padaria Exemplo, pães artesanais desde 1999.\nPão de fermentação natural: R$ 18.  \n";
$ks->ourCompany($texto, 'Padaria Exemplo');
$take('company_summary', 'own_com_nome', ['kind' => 'own', 'name' => 'Padaria Exemplo', 'text' => $texto]);
$ks->ourCompany($texto, null);
$take('company_summary', 'own_sem_nome', ['kind' => 'own', 'name' => null, 'text' => $texto]);
$ks->leadCompany($texto, 'Cliente Exemplo Ltda');
$take('company_summary', 'lead_com_nome', ['kind' => 'lead', 'name' => 'Cliente Exemplo Ltda', 'text' => $texto]);
$ks->leadCompany($texto, '');
$take('company_summary', 'lead_nome_vazio', ['kind' => 'lead', 'name' => '', 'text' => $texto]);

// 4. Ramificação de fluxo
$nextText = '{"responde_a_pergunta": true, "opcao": 1}';
$resolver = new FlowBranchResolver($gemini);
$branches = [
    ['label' => 'Sim', 'condition_type' => 'button', 'condition_value' => '', 'target' => 1],
    ['label' => ' Não ', 'condition_type' => 'button', 'condition_value' => 'Não', 'target' => 2],
    ['label' => '', 'condition_type' => 'ai', 'condition_value' => ' quer saber o preço ', 'target' => 3],
    ['label' => 'Talvez', 'condition_type' => 'ai', 'condition_value' => 'pede pra pensar', 'target' => 4],
    ['label' => '', 'condition_type' => 'ai', 'condition_value' => '', 'target' => 5],
];
$options = array_map(fn ($b) => ['label' => $b['label'], 'description' => $b['condition_value']], $branches);
$pergunta = '  Oi! '.str_repeat('Temos uma oferta especial pra você hoje. ', 50).'  ';
$resposta = '  quero sim, "manda" o link  ';
$resolver->resolveTarget($resposta, $branches, $pergunta);
$take('flow_branch', 'pergunta_longa_e_opcoes_variadas', ['question' => $pergunta, 'reply' => $resposta, 'options' => $options]);
$resolver->resolveTarget('qual o horário?', [$branches[0], $branches[3]], null);
$take('flow_branch', 'sem_pergunta', ['question' => null, 'reply' => 'qual o horário?', 'options' => [$options[0], $options[3]]]);
$resolver->resolveTarget('ok', [$branches[0]], '   ');
$take('flow_branch', 'pergunta_so_espacos', ['question' => '   ', 'reply' => 'ok', 'options' => [$options[0]]]);
$nextText = 'ok';

// 5. Passo de fluxo pela IA
$secoes = ["SOBRE A NOSSA EMPRESA:\nPadaria Exemplo, pães artesanais.", "SOBRE A EMPRESA DO LEAD:\nCafé Fictício."];
$ctx = Mockery::mock(CompanyContext::class);
$ctx->shouldReceive('sections')->andReturn($secoes);
app()->instance(CompanyContext::class, $ctx);
$composer = new FlowStepComposer($gemini);
$compose = (new ReflectionClass($composer))->getMethod('composeWithAi');

$flow = (new Flow)->forceFill(['context' => "Pão de fermentação natural\ncom 10% de desconto."]);
$step = (new FlowStep)->forceFill(['type' => 'ai', 'content' => 'Pergunte se a pessoa quer conhecer a oferta.']);
$step->setRelation('flow', $flow);
$lead = (new Lead)->forceFill(['name' => 'Joana Teste Silva', 'fields' => [
    ['label' => 'Cidade', 'value' => 'Recife'],
    ['label' => 'Vazio', 'value' => '   '],
    ['label' => 'Interesse', 'value' => ' pão integral '],
]]);
$compose->invoke($composer, $step, $lead, null);
$take('flow_compose', 'com_campos_e_contexto', [
    'lead_first_name' => 'Joana',
    'lead_fields' => [['label' => 'Cidade', 'value' => 'Recife'], ['label' => 'Interesse', 'value' => ' pão integral ']],
    'company_sections' => $secoes,
    'campaign_context' => "Pão de fermentação natural\ncom 10% de desconto.",
    'step_instruction' => 'Pergunte se a pessoa quer conhecer a oferta.',
    'history' => [],
]);

$ctx2 = Mockery::mock(CompanyContext::class);
$ctx2->shouldReceive('sections')->andReturn([]);
app()->instance(CompanyContext::class, $ctx2);
$step2 = (new FlowStep)->forceFill(['type' => 'ai', 'content' => 'Agradeça.']);
$step2->setRelation('flow', (new Flow)->forceFill(['context' => '   ']));
$lead2 = (new Lead)->forceFill(['name' => '', 'fields' => null]);
$compose->invoke($composer, $step2, $lead2, null);
$take('flow_compose', 'minimo', [
    'lead_first_name' => 'cliente',
    'lead_fields' => [],
    'company_sections' => [],
    'campaign_context' => '   ',
    'step_instruction' => 'Agradeça.',
    'history' => [],
]);

// 6. Memória do contato
$mensagens = function (int $n) {
    $out = collect();
    for ($i = 1; $i <= $n; $i++) {
        $m = (new Message)->forceFill([
            'id' => $i,
            'direction' => $i % 2 ? 'inbound' : 'outbound',
            'body' => $i === 3 ? null : "  mensagem {$i} sobre o pedido  ",
            'created_at' => Carbon::create(2026, 11, 3, 9, $i),
        ]);
        $out->push($m);
    }

    return $out;
};
$asInput = fn ($msgs) => $msgs->map(fn ($m) => [
    'at' => $m->created_at->format('d/m H:i'),
    'from' => $m->direction === 'outbound' ? 'us' : 'contact',
    'text' => trim((string) ($m->body ?? '[mídia]')),
])->values()->all();

foreach ([['com_resumo', 'Cliente quer pão integral.', 16], ['sem_resumo', null, 21]] as [$case, $previous, $n]) {
    $msgs = $mensagens($n);
    $person = Mockery::mock(Person::class)->makePartial();
    $person->shouldReceive('messages->when->orderBy->limit->get')->andReturn($msgs);
    $person->shouldReceive('saveQuietly')->andReturn(true);
    $person->setRawAttributes(['ai_summary' => $previous, 'ai_summary_upto_message_id' => null]);
    (new ContactMemory($gemini))->refreshIfNeeded($person);
    $take('contact_memory', $case, [
        'previous_summary' => $previous,
        'messages' => $asInput($msgs->slice(0, max(1, $msgs->count() - 5))->values()),
    ]);
}

file_put_contents($argv[1], json_encode($cases, JSON_PRETTY_PRINT | JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES | JSON_PRESERVE_ZERO_FRACTION)."\n");
echo count($cases)." casos\n";
foreach ($cases as $c) {
    if ($c['payload'] === null) {
        echo "SEM PAYLOAD: {$c['feature']} {$c['case']}\n";
    }
}
