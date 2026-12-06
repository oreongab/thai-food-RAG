const { test, expect } = require('@playwright/test');

const recipe = { id: 'example-recipe', recipe_name: 'ไข่ตุ๋นตัวอย่าง' };

function reply(answer, extra = {}) {
  return {
    answer,
    citations: [],
    choices: [],
    alternatives: [],
    adaptations: [],
    context: {},
    pending: null,
    ...extra,
  };
}

async function send(page, text) {
  await page.getByRole('textbox', { name: 'ข้อความ' }).fill(text);
  await page.getByRole('button', { name: 'ส่ง', exact: true }).click();
}

test('ส่งประเภทอาหารพร้อมหมวด บันทึกหลัง reload และล้างเมื่อเริ่มแชทใหม่', async ({ page }) => {
  let payload;
  await page.route('**/api/chat', route => {
    payload = route.request().postDataJSON();
    return route.fulfill({ json: reply('รับทราบครับ') });
  });
  await page.goto('/');
  await page.getByLabel('หมวดสูตร').selectOption('สูตรอาหารไทย');
  await page.getByLabel('ประเภทอาหาร').selectOption('ของหวาน');
  await send(page, 'ขอเมนูง่ายๆ');
  await expect(page.getByText('รับทราบครับ')).toBeVisible();
  expect(payload.category).toBe('สูตรอาหารไทย');
  expect(payload.meal_type).toBe('ของหวาน');
  await page.reload();
  await expect(page.getByLabel('ประเภทอาหาร')).toHaveValue('ของหวาน');
  await page.getByRole('button', { name: 'เริ่มแชทใหม่' }).click();
  await expect(page.getByLabel('ประเภทอาหาร')).toHaveValue('');
});

test('แสดงเมนูในแชทพร้อมลิงก์ต้นฉบับ โดยไม่แสดงรหัสอ้างอิงหรือสูตรแบบพับ', async ({ page }) => {
  await page.route('**/api/chat', route => route.fulfill({ json: reply(
    '**ไข่ตุ๋นตัวอย่าง** [S1] ใช้ไข่และน้ำ หากสนใจบอกวิธีทำได้',
    { citations: [recipe] },
  ) }));
  await page.goto('/');
  await send(page, 'มีไข่ ทำอะไรดี');
  const conversation = page.getByRole('log', { name: 'บทสนทนา' });
  await expect(conversation).toContainText('ไข่ตุ๋นตัวอย่าง');
  await expect(conversation).not.toContainText('[S1]');
  await expect(conversation).not.toContainText('**');
  await expect(conversation.getByRole('link', { name: 'อ่านสูตรต้นฉบับ: ไข่ตุ๋นตัวอย่าง' }))
    .toHaveAttribute('href', '/api/recipes/example-recipe/source');
  await expect(conversation.getByRole('group')).toHaveCount(0);
});

test('คำถามทั่วไปไม่แสดงลิงก์เมนูเมื่อ backend ไม่ส่งแหล่งสูตร', async ({ page }) => {
  await page.route('**/api/chat', route => route.fulfill({ json: reply('สวัสดีครับ ยินดีช่วยครับ') }));
  await page.goto('/');
  await send(page, 'สวัสดี');
  const conversation = page.getByRole('log', { name: 'บทสนทนา' });
  await expect(conversation).toContainText('สวัสดีครับ ยินดีช่วยครับ');
  await expect(conversation.getByRole('link', { name: /อ่านสูตรต้นฉบับ/ })).toHaveCount(0);
});

test('ข้อความที่ผู้ใช้พิมพ์แสดงตรงตามต้นฉบับ', async ({ page }) => {
  await page.route('**/api/chat', route => route.fulfill({ json: reply('รับทราบครับ') }));
  await page.goto('/');
  await send(page, '**ข้อความตัวอย่าง**');
  await expect(page.getByText('**ข้อความตัวอย่าง**', { exact: true })).toBeVisible();
  await expect(page.getByText('รับทราบครับ')).toBeVisible();
});

test('ส่งประวัติและข้อจำกัดต่อเนื่องให้ backend และคืนบทสนทนาหลัง reload', async ({ page }) => {
  const requests = [];
  await page.route('**/api/chat', async route => {
    requests.push(route.request().postDataJSON());
    const data = requests.length === 1
      ? reply('ลองไข่ตุ๋นตัวอย่าง', { citations: [recipe], context: { last_recipe_ids: [recipe.id], avoid: ['นม'] } })
      : reply('ปรับได้ตามวัตถุดิบที่มี', { context: { last_recipe_ids: [recipe.id], avoid: ['นม'] } });
    await route.fulfill({ json: data });
  });
  await page.goto('/');
  await send(page, 'มีไข่แต่ไม่มีนม');
  await expect(page.getByText('ลองไข่ตุ๋นตัวอย่าง')).toBeVisible();
  await send(page, 'ใช้อย่างอื่นแทนได้ไหม');
  await expect(page.getByText('ปรับได้ตามวัตถุดิบที่มี')).toBeVisible();
  expect(requests[1].history[0].question).toBe('มีไข่แต่ไม่มีนม');
  expect(requests[1].context.avoid).toContain('นม');
  await page.reload();
  await expect(page.getByText('ปรับได้ตามวัตถุดิบที่มี')).toBeVisible();
  await expect(page.getByText('มีไข่แต่ไม่มีนม')).toBeVisible();
});

test('เมื่อ API ล้มเหลว แจ้งข้อผิดพลาดและเก็บข้อความไว้ให้ลองใหม่', async ({ page }) => {
  await page.route('**/api/chat', route => route.fulfill({ status: 503, json: { detail: 'บริการไม่พร้อม' } }));
  await page.goto('/');
  await send(page, 'มีไข่ทำอะไรดี');
  await expect(page.getByRole('status').filter({ hasText: 'บริการไม่พร้อม' })).toBeVisible();
  await expect(page.getByRole('textbox', { name: 'ข้อความ' })).toHaveValue('มีไข่ทำอะไรดี');
  await expect(page.getByRole('button', { name: 'ส่ง', exact: true })).toBeEnabled();
});

test('ส่งข้อความซ้ำหลัง API ขัดข้องแล้วไม่แสดงข้อความผู้ใช้ซ้ำ', async ({ page }) => {
  let attempts = 0;
  await page.route('**/api/chat', async route => {
    attempts += 1;
    if (attempts === 1) {
      await route.fulfill({ status: 503, json: { detail: 'บริการไม่พร้อม' } });
    } else {
      await route.fulfill({ json: reply('ลองไข่ตุ๋นได้ครับ') });
    }
  });
  await page.goto('/');
  await send(page, 'มีไข่ทำอะไรดี');
  await expect(page.getByRole('status').filter({ hasText: 'บริการไม่พร้อม' })).toBeVisible();
  await page.getByRole('button', { name: 'ส่ง', exact: true }).click();
  await expect(page.getByText('ลองไข่ตุ๋นได้ครับ')).toBeVisible();
  await expect(page.getByText('มีไข่ทำอะไรดี', { exact: true })).toHaveCount(1);
});

test('เริ่มแชทใหม่ล้างบทสนทนาและบริบท', async ({ page }) => {
  await page.route('**/api/chat', route => route.fulfill({ json: reply('ข้อความเดิม') }));
  await page.goto('/');
  await send(page, 'สวัสดี');
  await expect(page.getByText('ข้อความเดิม')).toBeVisible();
  await page.getByRole('button', { name: 'เริ่มแชทใหม่' }).click();
  await expect(page.getByText('วันนี้อยากทำอะไรดี?')).toBeVisible();
  await expect(page.getByText('ข้อความเดิม')).toHaveCount(0);
  await page.reload();
  await expect(page.getByText('ข้อความเดิม')).toHaveCount(0);
});

test('จอมือถือแสดงช่องแชทและตัวกรองโดยไม่ล้นแนวนอน', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await page.route('**/api/chat', route => route.fulfill({ json: reply('รับทราบครับ') }));
  await page.goto('/');
  await expect(page.getByRole('textbox', { name: 'ข้อความ', exact: true })).toBeVisible();
  await expect(page.getByLabel('ประเภทอาหาร')).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.getByLabel('ประเภทอาหาร').selectOption('เครื่องดื่ม');
  await send(page, 'ขอเครื่องดื่ม');
  await expect(page.getByText('รับทราบครับ')).toBeVisible();
});

test('เว็บจริง: ถามเมนู ต่อด้วยการขอปรับวัตถุดิบ', async ({ page }, testInfo) => {
  test.skip(process.env.QA_LIVE !== '1', 'เปิด QA_LIVE=1 เมื่อต้องการเรียก Qdrant และ LLM จริง');
  test.setTimeout(300_000);
  await page.goto('/');
  await send(page, 'มีไข่ทำอะไรกินดี');
  const conversation = page.getByRole('log', { name: 'บทสนทนา' });
  await expect(page.getByRole('button', { name: 'ส่ง', exact: true })).toBeEnabled({ timeout: 180_000 });
  await expect(conversation).not.toContainText(/ผู้ช่วยตอบคำถามไม่สำเร็จ|เชื่อมต่อผู้ช่วย.*ไม่สำเร็จ/);
  await expect(conversation.getByRole('link', { name: /อ่านสูตรต้นฉบับ/ }).first())
    .toBeVisible();
  const sourcePath = await conversation.getByRole('link', { name: /อ่านสูตรต้นฉบับ/ }).first().getAttribute('href');
  const sourceResponse = await page.request.get(sourcePath);
  expect(sourceResponse.ok()).toBeTruthy();
  expect((await sourceResponse.text()).trim().length).toBeGreaterThan(0);
  await expect(conversation).not.toContainText(/\[S\d+\]/);
  await send(page, 'แต่ไม่มีนม ใช้อะไรแทนได้บ้าง');
  await expect(conversation).toContainText('แต่ไม่มีนม ใช้อะไรแทนได้บ้าง');
  await expect(page.getByRole('button', { name: 'ส่ง', exact: true })).toBeEnabled({ timeout: 180_000 });
  await expect(conversation).not.toContainText(/ผู้ช่วยตอบคำถามไม่สำเร็จ|เชื่อมต่อผู้ช่วย.*ไม่สำเร็จ/);
  await expect(page.getByRole('status').filter({ hasText: /ไม่สำเร็จ|ไม่พร้อม/ })).toHaveCount(0);
  console.log('LIVE_DIALOGUE:', await conversation.innerText());
  await page.screenshot({ path: testInfo.outputPath('live-dialogue.png'), fullPage: true });
});

test('เว็บจริง: คำทักทายไม่แนบสูตร', async ({ page }) => {
  test.skip(process.env.QA_LIVE !== '1', 'เปิด QA_LIVE=1 เมื่อต้องการเรียก LLM จริง');
  test.setTimeout(200_000);
  await page.goto('/');
  await send(page, 'สวัสดี วันนี้เป็นอย่างไรบ้าง');
  await expect(page.getByRole('button', { name: 'ส่ง', exact: true })).toBeEnabled({ timeout: 180_000 });
  const conversation = page.getByRole('log', { name: 'บทสนทนา' });
  await expect(conversation.getByText('ผู้ช่วย', { exact: true })).toHaveCount(1);
  await expect(conversation).not.toContainText(/ผู้ช่วยตอบคำถามไม่สำเร็จ|เชื่อมต่อผู้ช่วย.*ไม่สำเร็จ/);
  await expect(conversation.getByRole('link', { name: /อ่านสูตรต้นฉบับ/ })).toHaveCount(0);
  console.log('LIVE_GENERAL:', await conversation.innerText());
});

test('เว็บจริง: คำถามโภชนาการทั่วไปตอบตามบริบทโดยไม่แต่งตัวเลข', async ({ page }, testInfo) => {
  test.skip(process.env.QA_LIVE !== '1', 'เปิด QA_LIVE=1 เมื่อต้องการเรียก Typhoon จริง');
  test.setTimeout(200_000);
  await page.goto('/');
  const questions = ['อาหารมีผลต่อน้ำหนักอย่างไร', 'อาหารทอดทำให้อ้วนทุกครั้งไหม'];
  for (const question of questions) {
    await send(page, question);
    await expect(page.getByRole('button', { name: 'ส่ง', exact: true })).toBeEnabled({ timeout: 180_000 });
  }
  const conversation = page.getByRole('log', { name: 'บทสนทนา' });
  const answers = conversation.getByRole('article');
  await expect(answers).toHaveCount(4);
  for (const index of [1, 3]) {
    const text = await answers.nth(index).innerText();
    console.log('LIVE_NUTRITION_ANSWER:', index, text);
    expect(text.length).toBeGreaterThan(40);
    expect(text).not.toMatch(/ผู้ช่วยตอบคำถามไม่สำเร็จ|เชื่อมต่อผู้ช่วย.*ไม่สำเร็จ|คลังสูตรยังไม่มีข้อมูลโภชนาการ|ยังไม่พบสูตรที่มีหลักฐาน/);
    expect(text).not.toMatch(/\d+\s*(?:kcal|แคลอรี|กิโลแคลอรี|กรัมโปรตีน|กรัมไขมัน)/i);
    expect(text).not.toMatch(/[\u3400-\u9fff]/);
    expect(text).not.toMatch(/(?:เมนู|อาหาร).{0,20}(?:ไม่ทำให้อ้วน|กินแล้วไม่อ้วน)|รับประกันว่าจะ(?:ผอม|ลดน้ำหนัก)/);
  }
  const friedFoodAnswer = await answers.nth(3).innerText();
  expect(friedFoodAnswer).toMatch(/ทอด/);
  expect(friedFoodAnswer).toMatch(/น้ำหนัก|พลังงาน/);
  await expect(conversation.getByRole('link', { name: /อ่านสูตรต้นฉบับ/ })).toHaveCount(0);
  await expect(conversation).not.toContainText(/\[S\d+\]/);
  console.log('LIVE_GENERAL_NUTRITION:', await conversation.innerText());
  await page.screenshot({ path: testInfo.outputPath('live-general-nutrition.png'), fullPage: true });
});

test('เว็บจริง: สูตรเฉพาะที่ข้อมูลปริมาณไม่ครบต้องถามเพิ่มก่อนสรุปโภชนาการ', async ({ page }) => {
  test.skip(process.env.QA_LIVE !== '1', 'เปิด QA_LIVE=1 เมื่อต้องการเรียก Qdrant และ Typhoon จริง');
  test.setTimeout(200_000);
  await page.goto('/');
  await send(page, 'ไข่ดาวอ้วนไหม');
  await expect(page.getByRole('button', { name: 'ส่ง', exact: true })).toBeEnabled({ timeout: 180_000 });

  const conversation = page.getByRole('log', { name: 'บทสนทนา' });
  const assistant = conversation.getByRole('article').nth(1);
  await expect(conversation).not.toContainText(/ผู้ช่วยตอบคำถามไม่สำเร็จ|เชื่อมต่อผู้ช่วย.*ไม่สำเร็จ/);
  await expect(conversation.getByRole('link', { name: /อ่านสูตรต้นฉบับ/ }).first()).toBeVisible();

  const answer = await assistant.innerText();
  expect(answer).toMatch(/ปริมาณ|ข้อมูล.*ไม่พอ|ยังประเมิน|ยังบอกไม่ได้/);
  expect(answer).not.toMatch(/\d+\s*(?:kcal|แคลอรี|กิโลแคลอรี|กรัมโปรตีน|กรัมไขมัน)/i);
  expect(answer).not.toMatch(/\[S\d+\]/);
});

test('เว็บจริง: ขอเมนูง่ายแล้วขอทางเลือกที่ง่ายกว่า', async ({ page }) => {
  test.skip(process.env.QA_LIVE !== '1', 'เปิด QA_LIVE=1 เมื่อต้องการเรียก Qdrant และ Typhoon จริง');
  test.setTimeout(420_000);
  await page.goto('/');
  const firstResponse = page.waitForResponse(response => response.url().endsWith('/api/chat') && response.request().method() === 'POST', { timeout: 180_000 });
  await send(page, 'อยากได้เมนูทำง่ายๆใช้วัตถุดิบน้อยๆ');
  const firstData = await (await firstResponse).json();
  await expect(page.getByRole('button', { name: 'ส่ง', exact: true })).toBeEnabled({ timeout: 180_000 });
  const conversation = page.getByRole('log', { name: 'บทสนทนา' });
  await expect(conversation.getByRole('link', { name: /อ่านสูตรต้นฉบับ/ }).first()).toBeVisible();
  const firstSource = await conversation.getByRole('link', { name: /อ่านสูตรต้นฉบับ/ }).first().getAttribute('href');
  const nextResponse = page.waitForResponse(response => response.url().endsWith('/api/chat') && response.request().method() === 'POST', { timeout: 180_000 });
  await send(page, 'ยากไป ขอแบบง่ายกว่านี้');
  const nextData = await (await nextResponse).json();
  await expect(page.getByRole('button', { name: 'ส่ง', exact: true })).toBeEnabled({ timeout: 180_000 });
  const response = conversation.getByRole('article').last();
  await expect(response).not.toContainText(/ผู้ช่วยตอบคำถามไม่สำเร็จ|เชื่อมต่อผู้ช่วย.*ไม่สำเร็จ/);
  const nextSource = response.getByRole('link', { name: /อ่านสูตรต้นฉบับ/ }).first();
  await expect(nextSource).toBeVisible();
  expect(await nextSource.getAttribute('href')).not.toBe(firstSource);
  const countItems = card => (card?.ingredients?.match(/^\s*[-*•]\s+\S/gm) || []).length;
  const before = countItems(firstData.citations[0]);
  const after = countItems(nextData.citations[0]);
  if (before && after) expect(after).toBeLessThanOrEqual(before);
  console.log('LIVE_SIMPLE_REFINE:', await conversation.innerText());
});

test('เว็บจริง: เลือกประเภทของหวานและตรวจแหล่งสูตร', async ({ page }) => {
  test.skip(process.env.QA_LIVE !== '1', 'เปิด QA_LIVE=1 เมื่อต้องการเรียก Qdrant และ Typhoon จริง');
  test.setTimeout(240_000);
  await page.goto('/');
  await page.getByLabel('ประเภทอาหาร').selectOption('ของหวาน');
  const responsePromise = page.waitForResponse(response => response.url().endsWith('/api/chat') && response.request().method() === 'POST', { timeout: 180_000 });
  await send(page, 'ช่วยแนะนำของหวานทำง่าย');
  const response = await responsePromise;
  expect(response.ok()).toBeTruthy();
  const data = await response.json();
  expect(data.citations.length).toBeGreaterThan(0);
  expect(data.citations.every(card => card.meal_type === 'ของหวาน')).toBe(true);
  await expect(page.getByRole('log', { name: 'บทสนทนา' }).getByRole('link', { name: /อ่านสูตรต้นฉบับ/ }).first()).toBeVisible();
  console.log('LIVE_DESSERT:', data.answer, data.citations.map(card => card.recipe_name));
});
