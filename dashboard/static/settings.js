// Builds the settings panel: collapsible groups of sliders and toggles.

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function decimals(step) {
  const text = String(step);
  return text.includes(".") ? text.length - text.indexOf(".") - 1 : 0;
}

export class Settings {
  constructor(container) {
    this.container = container;
    this.groups = new Map();
  }

  // Body element of the group called `title`, created on first use.
  group(title, { open = true, note } = {}) {
    if (!this.groups.has(title)) {
      const details = element("details", "group");
      details.open = open;
      details.append(element("summary", "", title));
      const body = element("div", "group-body");
      if (note) body.append(element("p", "group-note", note));
      details.append(body);
      this.container.append(details);
      this.groups.set(title, body);
    }
    return this.groups.get(title);
  }

  // spec: { label, min, max, step, value, default, unit, log, format }
  // onInput fires while dragging, onChange once the value is committed.
  // Returns { set(value) } to update the control from outside.
  slider(body, spec, { onInput, onChange }) {
    const control = element("label", "control");
    const valueText = element("span");
    const output = element("output", "control-value");
    output.append(valueText);
    if (spec.unit) output.append(" ", element("small", "", spec.unit));
    const reset = element("button", "control-reset", "↺");
    reset.type = "button";
    reset.title = "Back to default";
    output.append(reset);

    const input = element("input");
    input.type = "range";
    // A log slider moves through 0..1000 and maps that onto min..max.
    const toSlider = (v) => (spec.log ? (1000 * Math.log(v / spec.min)) / Math.log(spec.max / spec.min) : v);
    const fromSlider = (s) => (spec.log ? spec.min * (spec.max / spec.min) ** (s / 1000) : s);
    input.min = spec.log ? 0 : spec.min;
    input.max = spec.log ? 1000 : spec.max;
    input.step = spec.log ? 1 : spec.step;

    const format = spec.format ?? ((v) => v.toFixed(decimals(spec.step)).replace("-", "−"));
    let dragging = false;
    const show = (value) => {
      valueText.textContent = format(value);
      const low = Number(input.min);
      input.style.setProperty("--fill", `${((input.value - low) / (input.max - low)) * 100}%`);
      control.classList.toggle("is-changed", Math.abs(value - spec.default) > 1e-9);
    };
    const set = (value) => {
      if (dragging) return; // do not fight the hand on the slider
      input.value = toSlider(value);
      show(value);
    };
    const read = () => {
      const value = fromSlider(Number(input.value));
      // 3 significant digits on a log slider, otherwise the slider's own steps
      return spec.log ? Number(value.toPrecision(3)) : value;
    };

    input.addEventListener("pointerdown", () => (dragging = true));
    window.addEventListener("pointerup", () => (dragging = false));
    input.addEventListener("input", () => {
      show(read());
      onInput?.(read());
    });
    input.addEventListener("change", () => {
      dragging = false;
      onChange?.(read());
    });
    reset.addEventListener("click", (event) => {
      event.preventDefault();
      set(spec.default);
      onInput?.(spec.default);
      onChange?.(spec.default);
    });

    control.append(element("span", "control-label", spec.label), output, input);
    body.append(control);
    set(spec.value);
    return { set, refresh: () => show(read()) };
  }

  toggle(body, spec, onChange) {
    const label = element("label", "toggle");
    const input = element("input");
    input.type = "checkbox";
    input.checked = spec.value;
    input.addEventListener("change", () => onChange(input.checked));
    label.append(element("span", "", spec.label), input);
    body.append(label);
    return { set: (value) => (input.checked = value) };
  }
}
