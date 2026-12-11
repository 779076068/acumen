let errorId = 0;

export function clearFieldError(input) {
  const field = input.closest('.field');
  const error = field?.querySelector('.field-error');
  if (!error) return;
  const descriptions = (input.getAttribute('aria-describedby') || '').split(' ').filter(id => id && id !== error.id);
  if (descriptions.length) input.setAttribute('aria-describedby', descriptions.join(' '));
  else input.removeAttribute('aria-describedby');
  error.remove();
  input.removeAttribute('aria-invalid');
  field.classList.remove('has-error');
}

function showFieldError(input, message) {
  const field = input.closest('.field');
  if (!field) return;
  clearFieldError(input);
  const error = document.createElement('span');
  error.className = 'field-error';
  error.id = 'field-error-' + ++errorId;
  error.textContent = message;
  field.append(error);
  input.setAttribute('aria-invalid', 'true');
  input.setAttribute('aria-describedby', [input.getAttribute('aria-describedby'), error.id].filter(Boolean).join(' '));
  field.classList.add('has-error');
}

function readValue(input, definition) {
  const type = input.dataset.type;
  if (type === 'bool') return input.checked;
  if (input.validity.badInput) throw new Error('请输入有效数字');
  const text = input.value.trim();
  if (text === '') {
    if (definition.required) throw new Error('请填写此字段');
    return undefined;
  }
  if (type === 'number' || type === 'int') {
    const value = Number(text);
    if (!Number.isFinite(value)) throw new Error('请输入有效数字');
    if ((type === 'int' || definition.type === 'integer') && !Number.isInteger(value)) throw new Error('请输入整数');
    if (input.validity.rangeUnderflow) throw new Error('最小值为 ' + input.min);
    if (input.validity.rangeOverflow) throw new Error('最大值为 ' + input.max);
    return value;
  }
  if (type === 'array' || type === 'object' || type === 'json') {
    let value;
    try { value = JSON.parse(text); } catch { throw new Error('JSON 格式不正确'); }
    if (type === 'array' && !Array.isArray(value)) throw new Error('请输入 JSON 数组');
    if (type === 'object' && (!value || Array.isArray(value) || typeof value !== 'object')) throw new Error('请输入 JSON 对象');
    if (value === null && definition.required) throw new Error('请填写此字段');
    return value;
  }
  return type === 'enum' && Array.isArray(definition.enum)
    ? definition.enum.find(option => String(option) === input.value)
    : input.dataset.port !== undefined ? text : input.value;
}

export function readFields(container, kind, definitions = {}) {
  const entries = [];
  if (!container) return { values: {}, invalid: null };
  let invalid = null;
  for (const input of container.querySelectorAll('[data-' + kind + ']')) {
    const name = input.dataset[kind];
    clearFieldError(input);
    try {
      const value = readValue(input, definitions[name] || {});
      if (value !== undefined) entries.push([name, value]);
    } catch (error) {
      showFieldError(input, error.message);
      invalid ||= input;
    }
  }
  return { values: Object.fromEntries(entries), invalid };
}

export function showRequestFieldErrors(container, error) {
  const fields = Array.from(container.querySelectorAll('[data-port], [data-param], [data-wparam]'));
  const missing = error.data?.missing_inputs || [];
  const issues = Array.isArray(error.data?.issues) ? error.data.issues : [];
  let first = null;
  for (const input of fields) {
    const name = input.dataset.port ?? input.dataset.param ?? input.dataset.wparam;
    const issue = issues.find(item => Array.isArray(item.loc) && item.loc.at(-1) === name);
    if (!issue && !(input.dataset.port !== undefined && missing.includes(name))) continue;
    showFieldError(input, issue?.msg || '请填写此字段');
    first ||= input;
  }
  first?.focus();
  return !!first;
}
