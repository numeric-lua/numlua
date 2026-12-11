--
-- Array-like inputs for ediff1d/gradient/average/trapz/unwrap.
--

local numlua = require("numlua")

test("ediff1d accepts a table", function()
  assert_tensor(numlua.ediff1d({ 1, 4, 9 }), { 3, 5 })
end)

test("gradient accepts a table", function()
  assert_tensor(numlua.gradient({ 1, 4, 9 }), { 3, 4, 5 })
end)

test("average accepts a table", function()
  assert_near(numlua.average({ 1, 2, 3 }):item(), 2, 1e-6)
end)

test("trapz accepts a table", function()
  assert_near(numlua.trapz({ 1, 2, 3 }):item(), 4, 1e-6)
end)

test("unwrap accepts a table", function()
  assert_near(numlua.unwrap({ 0, 3.5, 7 }):totable(),
    { 0, 3.5 - 2 * math.pi, 7 - 4 * math.pi }, 1e-5)
end)
