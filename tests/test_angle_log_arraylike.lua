--
-- Array-like inputs for angle/log-add helpers.
--

local numlua = require("numlua")

test("deg2rad accepts a table", function()
  assert_near(numlua.deg2rad({ 0, 180 }):totable(), { 0, math.pi }, 1e-6)
end)

test("rad2deg accepts a table", function()
  assert_near(numlua.rad2deg({ 0, math.pi }):totable(), { 0, 180 }, 1e-5)
end)

test("logaddexp accepts tables", function()
  local expected = math.log(math.exp(1) + math.exp(2))
  assert_near(numlua.logaddexp({ 1 }, { 2 }):item(), expected, 1e-6)
end)

test("logaddexp2 accepts tables", function()
  local expected = math.log(2 + 4) / math.log(2)
  assert_near(numlua.logaddexp2({ 2 }, { 1 }):item(), expected, 1e-6)
end)

test("heaviside accepts a table", function()
  assert_tensor(numlua.heaviside({ -1, 0, 2 }, 0.5), { 0, 0.5, 1 })
end)
