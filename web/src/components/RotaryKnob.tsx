import React, { useRef, useState } from 'react';
import { clamp } from '../audio/coords';

interface RotaryKnobProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  defaultValue?: number;
  unit?: string;
  precision?: number;
  accent?: boolean;
  onChange: (value: number) => void;
}

const START_ANGLE = -135;
const END_ANGLE = 135;

function polarToCartesian(cx: number, cy: number, r: number, angleDeg: number) {
  const rad = ((angleDeg - 90) * Math.PI) / 180;
  return { x: cx + r * Math.cos(rad), y: cy + r * Math.sin(rad) };
}

function describeArc(cx: number, cy: number, r: number, startAngle: number, endAngle: number): string {
  const start = polarToCartesian(cx, cy, r, endAngle);
  const end = polarToCartesian(cx, cy, r, startAngle);
  const largeArc = Math.abs(endAngle - startAngle) > 180 ? 1 : 0;
  return `M ${start.x.toFixed(2)} ${start.y.toFixed(2)} A ${r} ${r} 0 ${largeArc} 0 ${end.x.toFixed(2)} ${end.y.toFixed(2)}`;
}

export const RotaryKnob: React.FC<RotaryKnobProps> = ({
  label,
  value,
  min,
  max,
  step = 0.01,
  defaultValue,
  unit = '',
  precision = 1,
  accent = false,
  onChange,
}) => {
  const [dragging, setDragging] = useState(false);
  const startYRef = useRef(0);
  const startValRef = useRef(value);

  const normalized = clamp((value - min) / (max - min || 1), 0, 1);
  const angle = START_ANGLE + normalized * (END_ANGLE - START_ANGLE);
  const indicator = polarToCartesian(26, 26, 12, angle);
  const center = polarToCartesian(26, 26, 3, angle);

  const handlePointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragging(true);
    startYRef.current = e.clientY;
    startValRef.current = value;
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!dragging) return;
    const dy = startYRef.current - e.clientY;
    const sensitivity = e.shiftKey ? 0.0018 : 0.006;
    const delta = dy * sensitivity * (max - min);
    const snapped = Math.round((startValRef.current + delta) / step) * step;
    onChange(clamp(Number(snapped.toFixed(4)), min, max));
  };

  const handlePointerUp = (e: React.PointerEvent<SVGSVGElement>) => {
    if (dragging) {
      setDragging(false);
      try {
        e.currentTarget.releasePointerCapture(e.pointerId);
      } catch {
        // Ignore if pointer already released
      }
    }
  };

  const handleDoubleClick = () => {
    if (typeof defaultValue === 'number') {
      onChange(clamp(defaultValue, min, max));
    }
  };

  const strokeColor = dragging || accent ? 'var(--accent)' : 'var(--text-primary)';

  return (
    <div
      className="flex flex-col items-center select-none"
      style={{ gap: 4 }}
      title="Drag vertically to adjust · Shift-drag for fine control · Double-click to reset"
    >
      <svg
        width={48}
        height={48}
        viewBox="0 0 52 52"
        role="slider"
        aria-label={label}
        aria-valuemin={min}
        aria-valuemax={max}
        aria-valuenow={value}
        tabIndex={0}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onDoubleClick={handleDoubleClick}
        onKeyDown={(e) => {
          const factor = e.shiftKey ? 0.1 : 1;
          if (e.key === 'ArrowUp' || e.key === 'ArrowRight') {
            e.preventDefault();
            onChange(clamp(value + step * 5 * factor, min, max));
          } else if (e.key === 'ArrowDown' || e.key === 'ArrowLeft') {
            e.preventDefault();
            onChange(clamp(value - step * 5 * factor, min, max));
          }
        }}
        style={{ cursor: 'ns-resize', outline: 'none' }}
      >
        {/* Background track arc */}
        <path
          d={describeArc(26, 26, 21, START_ANGLE, END_ANGLE)}
          fill="none"
          stroke="var(--border-strong)"
          strokeWidth={2}
          strokeLinecap="butt"
        />
        {/* Active value arc */}
        {normalized > 0.005 && (
          <path
            d={describeArc(26, 26, 21, START_ANGLE, angle)}
            fill="none"
            stroke={strokeColor}
            strokeWidth={2}
            strokeLinecap="butt"
          />
        )}
        {/* Machined cap */}
        <circle
          cx={26}
          cy={26}
          r={15}
          fill="var(--bg-surface)"
          stroke={dragging ? 'var(--accent)' : 'var(--border-strong)'}
          strokeWidth={1}
        />
        {/* Pointer tick */}
        <line
          x1={center.x}
          y1={center.y}
          x2={indicator.x}
          y2={indicator.y}
          stroke={strokeColor}
          strokeWidth={2}
          strokeLinecap="square"
        />
      </svg>
      <span className="micro-label">{label}</span>
      <span
        className="font-mono-num"
        style={{ fontSize: 11, color: dragging || accent ? 'var(--accent)' : 'var(--text-primary)' }}
      >
        {value.toFixed(precision)}
        {unit}
      </span>
    </div>
  );
};
