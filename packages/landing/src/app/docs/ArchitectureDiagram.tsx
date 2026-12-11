import type { FC } from 'react';

const W = 860;
const BOX_W = 420;
const BOX_X = (W - BOX_W) / 2;

const Box: FC<{
  y: number;
  h?: number;
  title: string;
  sub?: string;
  accent?: boolean;
}> = ({ y, h = 56, title, sub, accent }) => (
  <g>
    <rect
      x={BOX_X}
      y={y}
      width={BOX_W}
      height={h}
      rx={10}
      fill={accent ? '#0A0A0A' : '#FFFFFF'}
      stroke={accent ? '#0A0A0A' : '#D1D5DB'}
      strokeWidth={1.5}
    />
    <text
      x={W / 2}
      y={sub ? y + h / 2 - 2 : y + h / 2 + 5}
      textAnchor="middle"
      fontFamily="Inter, Arial, Helvetica, sans-serif"
      fontSize={15}
      fontWeight={600}
      fill={accent ? '#FFFFFF' : '#111827'}>
      {title}
    </text>
    {sub && (
      <text
        x={W / 2}
        y={y + h / 2 + 16}
        textAnchor="middle"
        fontFamily="Inter, Arial, Helvetica, sans-serif"
        fontSize={11}
        fill={accent ? '#D1D5DB' : '#6B7280'}>
        {sub}
      </text>
    )}
  </g>
);

const Arrow: FC<{ y1: number; y2: number; x?: number; dashed?: boolean }> = ({
  y1,
  y2,
  x = W / 2,
  dashed,
}) => (
  <line
    x1={x}
    y1={y1}
    x2={x}
    y2={y2}
    stroke="#6B7280"
    strokeWidth={1.5}
    strokeDasharray={dashed ? '5 4' : undefined}
    markerEnd="url(#docs-arrow)"
  />
);

const ArchitectureDiagram: FC = () => (
  <svg
    viewBox={`0 0 ${W} 720`}
    className="mx-auto my-8 w-full max-w-3xl"
    role="img"
    aria-label="obrian architecture: a recording file flows through load_recording into BrainRecording, then through the CLI, Python SDK or REST API into BrainRuntime, a manifest and adapter, and encode producing output plus provenance">
    <defs>
      <marker
        id="docs-arrow"
        markerWidth="8"
        markerHeight="8"
        refX="7"
        refY="4"
        orient="auto">
        <path d="M0,0 L8,4 L0,8 Z" fill="#6B7280" />
      </marker>
    </defs>

    <Box
      y={10}
      title="Recording file"
      sub=".fif · .edf · .bdf · .npy · .snirf …"
    />
    <Arrow y1={72} y2={100} />
    <Box
      y={100}
      title="load_recording()"
      sub="format loaders — metadata only, no resampling"
    />
    <Arrow y1={162} y2={190} />
    <Box
      y={190}
      title="BrainRecording"
      sub="data · modality · channels · sampling rate"
    />
    <Arrow y1={252} y2={280} />
    <Box
      y={280}
      title="obrian CLI · Python SDK · REST API"
      sub="obrian run / BrainRuntime / obrian serve — one runtime, three surfaces"
    />
    <Arrow y1={342} y2={370} />
    <Box
      y={370}
      title="BrainRuntime.load(model)"
      sub="device resolution: cuda → mps → cpu"
      accent
    />
    <Arrow y1={432} y2={470} />

    {/* manifest + adapter side by side */}
    <g>
      <rect
        x={180}
        y={470}
        width={240}
        height={72}
        rx={10}
        fill="#FFFFFF"
        stroke="#D1D5DB"
        strokeWidth={1.5}
      />
      <text
        x={300}
        y={500}
        textAnchor="middle"
        fontFamily="Inter, Arial, Helvetica, sans-serif"
        fontSize={14}
        fontWeight={600}
        fill="#111827">
        ModelManifest
      </text>
      <text
        x={300}
        y={520}
        textAnchor="middle"
        fontFamily="Inter, Arial, Helvetica, sans-serif"
        fontSize={11}
        fill="#6B7280">
        YAML registry · capabilities
      </text>

      <rect
        x={440}
        y={470}
        width={240}
        height={72}
        rx={10}
        fill="#FFFFFF"
        stroke="#D1D5DB"
        strokeWidth={1.5}
      />
      <text
        x={560}
        y={500}
        textAnchor="middle"
        fontFamily="Inter, Arial, Helvetica, sans-serif"
        fontSize={14}
        fontWeight={600}
        fill="#111827">
        BaseModelAdapter
      </text>
      <text
        x={560}
        y={520}
        textAnchor="middle"
        fontFamily="Inter, Arial, Helvetica, sans-serif"
        fontSize={11}
        fill="#6B7280">
        validate_input → encode → get_info
      </text>

      <line
        x1={420}
        y1={506}
        x2={440}
        y2={506}
        stroke="#6B7280"
        strokeWidth={1.5}
        markerEnd="url(#docs-arrow)"
      />
    </g>

    {/* weights feed the adapter */}
    <g>
      <rect
        x={706}
        y={486}
        width={140}
        height={56}
        rx={10}
        fill="#F9FAFB"
        stroke="#D1D5DB"
        strokeWidth={1.5}
        strokeDasharray="4 3"
      />
      <text
        x={776}
        y={508}
        textAnchor="middle"
        fontFamily="Inter, Arial, Helvetica, sans-serif"
        fontSize={12}
        fontWeight={600}
        fill="#111827">
        model weights
      </text>
      <text
        x={776}
        y={526}
        textAnchor="middle"
        fontFamily="Inter, Arial, Helvetica, sans-serif"
        fontSize={10}
        fill="#6B7280">
        ~/.obrian/models/&lt;id&gt;/
      </text>
      <line
        x1={706}
        y1={514}
        x2={680}
        y2={514}
        stroke="#6B7280"
        strokeWidth={1.5}
        strokeDasharray="4 3"
        markerEnd="url(#docs-arrow)"
      />
    </g>

    <Arrow y1={556} y2={584} x={430} />
    <Box y={584} title="encode()" sub="capability + modality validated first" />
    <Arrow y1={640} y2={662} />
    <Box
      y={662}
      h={48}
      title="output + provenance"
      sub="embeddings/tokens · reproducibility record"
      accent
    />
  </svg>
);

export default ArchitectureDiagram;
