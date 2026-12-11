(async () => {
  const input = document.getElementById('composer-input');
  const btn = document.querySelector('[data-action="chat-send"]');
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const send = async (text, ms) => {
    input.value = text;
    btn.click();
    await wait(ms);
  };
  await send('上次运行怎么样', 2200);
  await send('跑 quick-prelabel，图片在 D:/visionagent/data/demo/images，没有权重先用 mock', 7000);
  return {
    msgs: document.querySelectorAll('#chat-body .msg').length,
    cards: document.querySelectorAll('#chat-body .chat-card').length,
    drawerOpen: !document.getElementById('chat-drawer').hidden
  };
})()
