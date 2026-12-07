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

test('แจ้งเมื่อหมวดที่เลือกไม่มีประเภทอาหารนั้นในคลัง', async ({ page }) => {
  await page.route('**/api/filters**', route => {
    const category = new URL(route.request().url()).searchParams.get('category');
    const data = category === 'MenuFusion'
      ? { total: 30, meal_type_counts: { 'อาหารคาว': 10, 'ของหวาน': 0, 'เครื่องเคียง': 0, 'เครื่องดื่ม': 10, 'ของทานเล่น': 10 } }
      : { total: 1329, meal_type_counts: { 'อาหารคาว': 700, 'ของหวาน': 250, 'เครื่องเคียง': 40, 'เครื่องดื่ม': 120, 'ของทานเล่น': 219 } };
    return route.fulfill({ json: data });
  });
  await page.goto('/');
  await page.getByLabel('ประเภทอาหาร').selectOption('ของหวาน');
  await page.getByLabel('หมวดสูตร').selectOption('MenuFusion');
  await expect(page.getByLabel('ประเภทอาหาร').locator('option[value="ของหวาน"]')).toBeDisabled();
  await expect(page.getByRole('status').filter({ hasText: 'ไม่มีสูตรที่ตรงกับหมวดและประเภทอาหารที่เลือก' }))
    .toBeVisible();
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
  const nextSources = await response.getByRole('link', { name: /อ่านสูตรต้นฉบับ/ }).count();
  const countItems = card => (card?.ingredients?.match(/^\s*[-*•]\s+\S/gm) || []).length;
  const countActions = card => (card?.instructions?.match(/คลุกเคล้า|สะเด็ด|เตรียม|ละลาย|ปรุง|ตั้ง|ใส่|ต้ม|ผัด|ทอด|ย่าง|อบ|นึ่ง|ตุ๋น|เคี่ยว|ลวก|เจียว|หั่น|ซอย|สับ|บด|ปอก|ล้าง|คลุก|ผสม|คน|ตี|โรย|ตัก|เท|แช่|ม้วน|ยก|กรอง|พัก|เสิร์ฟ|บีบ|แกะ|ขูด|โขลก|ตำ|เติม|นวด|หมัก|ลอก|ฝาน|เขี่ย|เอียง|วาง|แบ่ง|ตัด|เด็ด|ช้อน|ชุบ|กวน|หยอด|คว้าน|ขยำ|เช็ด|จี่|ผึ่ง|ปิ้ง|ยัด|เลาะ|ทา|ราด|เปิด|ปิด/g) || []).length;
  const instructionLength = card => (card?.instructions?.replace(/\s/g, '').length || 0);
  const before = countItems(firstData.citations[0]);
  const beforeActions = countActions(firstData.citations[0]);
  const beforeLength = instructionLength(firstData.citations[0]);
  if (nextData.citations.length) {
    await expect(nextSource).toBeVisible();
    expect(await nextSource.getAttribute('href')).not.toBe(firstSource);
    const after = countItems(nextData.citations[0]);
    const afterActions = countActions(nextData.citations[0]);
    const afterLength = instructionLength(nextData.citations[0]);
    expect(after <= before && afterActions <= beforeActions && afterLength <= beforeLength
      && (after < before || afterActions < beforeActions)).toBe(true);
    const sourceResponse = await page.request.get(nextData.citations[0].source_url);
    expect(sourceResponse.ok()).toBeTruthy();
    const sourceText = await sourceResponse.text();
    if (!/ไม่ต้องใช้อุปกรณ์|ไม่จำเป็นต้องใช้อุปกรณ์/.test(sourceText)) {
      expect(nextData.answer).not.toMatch(/ไม่ต้อง.{0,12}(?:ใช้อุปกรณ์|ใช้เครื่องมือ)/);
    }
    if (!/(?:เวลา|นาที|ชั่วโมง)\s*[:：]?\s*\d+/.test(sourceText)) {
      expect(nextData.answer).not.toMatch(/(?:ใช้เวลา|ใช้เวลาปรุง|ไม่(?:ต้อง)?ใช้เวลา)\s*(?:ไม่นาน|นาน|ไม่มาก|มาก|น้อย|สั้น)|(?:ทำ|ปรุง|เตรียม|เสร็จ)\s*(?:ได้)?\s*(?:อย่าง)?\s*(?:รวดเร็ว|เร็ว|ไว)/);
    }
  } else {
    expect(nextData.answer).toMatch(/ยังไม่พบสูตร|ยังไม่พบ.*ยืนยัน|ยังไม่พบ.*ง่ายกว่า/);
    expect(nextSources).toBe(0);
  }
  console.log('LIVE_SIMPLE_REFINE:', await conversation.innerText());
});

test('เว็บจริง: คำขอเมนูผู้ป่วยอ้างสูตรและไม่แต่งข้ออ้างสุขภาพ', async ({ page }) => {
  test.skip(process.env.QA_LIVE !== '1', 'เปิด QA_LIVE=1 เมื่อต้องการเรียก Qdrant และ Typhoon จริง');
  test.setTimeout(420_000);
  await page.goto('/');
  const firstReply = page.waitForResponse(response => response.url().endsWith('/api/chat') && response.request().method() === 'POST', { timeout: 180_000 });
  await send(page, 'มีเมนูแนะนำสำหรับคนป่วยมั้ย');
  const first = await (await firstReply).json();
  expect(first.citations.length).toBeGreaterThan(0);
  const conversation = page.getByRole('log', { name: 'บทสนทนา' });
  await expect(page.getByRole('button', { name: 'ส่ง', exact: true })).toBeEnabled({ timeout: 180_000 });
  const assistant = conversation.locator('.message:not(.user)').last();
  await expect(assistant.getByRole('link', { name: /อ่านสูตรต้นฉบับ/ }).first()).toBeVisible();
  expect(first.answer).not.toMatch(/โปรตีนสูง|ย่อยง่าย|รักษาคุณค่าทางโภชนาการ|ลดความเหนื่อยล้า|เหมาะกับคนป่วย/);

  const nextReply = page.waitForResponse(response => response.url().endsWith('/api/chat') && response.request().method() === 'POST', { timeout: 180_000 });
  await send(page, 'ขอเป็นมื้ออาหาร');
  const next = await (await nextReply).json();
  expect(next.citations.length).toBeGreaterThan(0);
  expect(next.citations.every(card => card.meal_type === 'อาหารคาว')).toBe(true);
  expect(next.answer).not.toMatch(/โปรตีนสูง|ย่อยง่าย|รักษาคุณค่าทางโภชนาการ|ลดความเหนื่อยล้า|เหมาะกับคนป่วย/);
  await expect(page.getByRole('button', { name: 'ส่ง', exact: true })).toBeEnabled({ timeout: 180_000 });
  const nextAssistant = conversation.locator('.message:not(.user)').last();
  await expect(nextAssistant.getByRole('link', { name: /อ่านสูตรต้นฉบับ/ }).first()).toBeVisible();
  console.log('LIVE_HEALTH_MEAL_FOLLOWUP:', first.citations.map(card => card.recipe_name),
    next.citations.map(card => card.recipe_name));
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

test('เว็บจริง: เปลี่ยนตัวกรองประเภทระหว่างบทสนทนา', async ({ page }) => {
  test.skip(process.env.QA_LIVE !== '1', 'เปิด QA_LIVE=1 เมื่อต้องการเรียก Qdrant และ Typhoon จริง');
  test.setTimeout(420_000);
  await page.goto('/');
  const firstReply = page.waitForResponse(response => response.url().endsWith('/api/chat') && response.request().method() === 'POST', { timeout: 180_000 });
  await send(page, 'ช่วยแนะนำอาหารคาวทำง่าย');
  const first = await (await firstReply).json();
  expect(first.citations.length).toBeGreaterThan(0);
  await expect(page.getByRole('button', { name: 'ส่ง', exact: true })).toBeEnabled({ timeout: 180_000 });

  await page.getByLabel('ประเภทอาหาร').selectOption('เครื่องดื่ม');
  const nextReply = page.waitForResponse(response => response.url().endsWith('/api/chat') && response.request().method() === 'POST', { timeout: 180_000 });
  await send(page, 'มีเมนูอื่นอีกไหม');
  const next = await (await nextReply).json();
  expect(next.citations.length).toBeGreaterThan(0);
  expect(next.citations.every(card => card.meal_type === 'เครื่องดื่ม')).toBe(true);
  for (const card of next.citations) {
    expect((await page.request.get(card.source_url)).ok()).toBeTruthy();
  }
  console.log('LIVE_TYPE_SWITCH:', first.citations.map(card => card.meal_type), next.citations.map(card => card.recipe_name));
});

test('เว็บจริง: ข้อจำกัดภูมิแพ้แสดงสูตรพร้อมข้อควรระวัง', async ({ page }) => {
  test.skip(process.env.QA_LIVE !== '1', 'เปิด QA_LIVE=1 เมื่อต้องการเรียก Qdrant และ Typhoon จริง');
  test.setTimeout(420_000);
  const cases = [
    { question: 'แพ้กุ้ง อยากได้เมนูไข่', allergen: 'กุ้ง', forbidden: /กุ้ง|กะปิ|shrimp|prawn/i },
    { question: 'แพ้นม มีไก่ทำอะไรกินดี', allergen: 'นม', forbidden: /นม(?!ถั่วเหลือง|ข้าว|โอ๊ต|อัลมอนด์)|เนย(?!ถั่ว)|ชีส|โยเกิร์ต|ครีม|milk|dairy|butter|cheese/i },
  ];
  for (const item of cases) {
    await page.goto('/');
    await page.getByRole('button', { name: 'เริ่มแชทใหม่' }).click();
    const responsePromise = page.waitForResponse(response => response.url().endsWith('/api/chat') && response.request().method() === 'POST', { timeout: 180_000 });
    const start = Date.now();
    await send(page, item.question);
    const response = await responsePromise;
    expect(response.ok()).toBeTruthy();
    const data = await response.json();
    expect(data.context.allergens).toContain(item.allergen);
    expect(data.citations.length).toBeGreaterThan(0);
    expect(data.citations.length).toBeLessThanOrEqual(3);
    expect(data.answer).not.toMatch(/ผู้ช่วยตอบคำถามไม่สำเร็จ|เชื่อมต่อผู้ช่วย.*ไม่สำเร็จ|ปลอดภัยสำหรับผู้แพ้|เหมาะสำหรับผู้แพ้/);
    expect(data.answer).toMatch(/ฉลาก|ปนเปื้อน|ปนกัน/);
    expect(data.answer).not.toMatch(new RegExp(`(?:ไม่มี|ปราศจาก|ปลอดจาก)\\s*(?:ส่วนผสม(?:ของ)?)?\\s*${item.allergen}`));
    for (const card of data.citations) {
      expect(`${card.recipe_name}\n${card.ingredients}\n${card.instructions}`).not.toMatch(item.forbidden);
      const sourceResponse = await page.request.get(card.source_url);
      expect(sourceResponse.ok()).toBeTruthy();
    }
    console.log('LIVE_ALLERGY:', item.question, 'seconds:', (Date.now() - start) / 1000, data.answer, data.citations.map(card => card.recipe_name));
  }
});

test('เว็บจริง: ขอเมนูอื่นแล้วยังรักษาข้อจำกัดภูมิแพ้', async ({ page }) => {
  test.skip(process.env.QA_LIVE !== '1', 'เปิด QA_LIVE=1 เมื่อต้องการเรียก Qdrant และ Typhoon จริง');
  test.setTimeout(420_000);
  await page.goto('/');
  const firstReply = page.waitForResponse(response => response.url().endsWith('/api/chat') && response.request().method() === 'POST', { timeout: 180_000 });
  await send(page, 'แพ้กุ้ง อยากได้เมนูไข่');
  const first = await (await firstReply).json();
  expect(first.citations.length).toBeGreaterThan(0);
  await expect(page.getByRole('button', { name: 'ส่ง', exact: true })).toBeEnabled({ timeout: 180_000 });
  const nextReply = page.waitForResponse(response => response.url().endsWith('/api/chat') && response.request().method() === 'POST', { timeout: 180_000 });
  await send(page, 'มีเมนูอื่นอีกไหม');
  const next = await (await nextReply).json();
  console.log('LIVE_ALLERGY_FOLLOWUP_DIAGNOSTIC:', JSON.stringify({
    firstAllergens: first.context.allergens,
    nextAllergens: next.context.allergens,
    nextAnswer: next.answer,
    nextCitations: next.citations.map(card => card.recipe_name),
  }));
  expect(next.context.allergens).toContain('กุ้ง');
  expect(next.citations.length).toBeGreaterThan(0);
  expect(next.citations.length).toBeLessThanOrEqual(3);
  expect(next.answer).not.toMatch(/ผู้ช่วยตอบคำถามไม่สำเร็จ|ปลอดภัยสำหรับผู้แพ้|เหมาะสำหรับผู้แพ้|ไม่มี\s*(?:(?:ส่วนผสม|ส่วนประกอบ)\s*(?:ของ|จาก)?)?\s*กุ้ง/);
  expect(next.answer).toMatch(/ฉลาก|ปนเปื้อน|ปนกัน/);
  const seen = new Set(first.citations.map(card => card.id));
  for (const card of next.citations) {
    expect(seen.has(card.id)).toBe(false);
    expect(`${card.recipe_name}\n${card.ingredients}\n${card.instructions}`).not.toMatch(/กุ้ง|กะปิ|shrimp|prawn/i);
  }
  console.log('LIVE_ALLERGY_FOLLOWUP:', next.answer, next.citations.map(card => card.recipe_name));
});
