--
-- NumpyVersion, set_string_function, show_config/show_runtime, get_include.
--

local numlua = require("numlua")

test("NumpyVersion parses versions and pre-releases", function()
  local v = numlua.lib.NumpyVersion("1.8.2")
  assert_eq(v.version, "1.8.2")
  assert_eq(v.major, 1)
  assert_eq(v.minor, 8)
  assert_eq(v.bugfix, 2)
  assert_eq(v.pre_release, "final")
  assert_eq(v.is_devversion, false)
  local alpha = numlua.lib.NumpyVersion("2.0.0a1")
  assert_eq(alpha.pre_release, "a1")
  local beta = numlua.lib.NumpyVersion("2.0.0b2.dev0")
  assert_eq(beta.pre_release, "b2")
  assert_eq(beta.is_devversion, true)
  local rc = numlua.lib.NumpyVersion("2.0.0rc1")
  assert_eq(rc.pre_release, "rc1")
  assert_error(function() numlua.lib.NumpyVersion("bad") end,
    "Not a valid numpy version string")
  assert_error(function() numlua.lib.NumpyVersion(1) end,
    "version string")
end)

test("NumpyVersion compares order and strings", function()
  local a = numlua.lib.NumpyVersion("1.8.0")
  local b = numlua.lib.NumpyVersion("1.8.1")
  assert_true(a < b)
  assert_true(a <= b)
  assert_true(b > a)
  assert_true(b >= a)
  assert_true(a == numlua.lib.NumpyVersion("1.8.0"))
  assert_true(numlua.lib.NumpyVersion("1.8.0a1") < a)
  assert_true(numlua.lib.NumpyVersion("1.8.0.dev0") < a)
  assert_eq(a:compare("1.8.1"), -1)
  assert_eq(tostring(a), "NumpyVersion(1.8.0)")
  assert_error(function() a:compare(1) end, "invalid object")
end)

test("set_string_function installs str/repr hooks", function()
  numlua.set_string_function(function() return "custom-str" end, false)
  numlua.set_string_function(function() return "custom-repr" end, true)
  assert_eq(numlua.array_str({ 1, 2 }), "custom-str")
  assert_eq(numlua.array_repr({ 1, 2 }), "custom-repr")
  assert_true(numlua.array_str(numlua.array({ 1, 2 }),
    { separator = "," }) ~= "custom-str")
  numlua.set_string_function(nil, false)
  numlua.set_string_function(nil, true)
  assert_eq(numlua.array_str(numlua.array({ 1, 2 })), "[1 2]")
  assert_error(function()
    numlua.set_string_function(function() return 1 end)
    numlua.array_repr({ 1 })
  end, "return a string")
  numlua.set_string_function(nil, true)
  assert_error(function() numlua.set_string_function(1) end, "function or nil")
  assert_error(function() numlua.set_string_function(nil, 1) end,
    "boolean")
end)

test("show_config/show_runtime return info and print", function()
  local printed = {}
  local original = print
  print = function(...)
    local parts = {}
    for index = 1, select("#", ...) do parts[index] = tostring(select(index, ...)) end
    printed[#printed + 1] = table.concat(parts, " ")
  end
  local config = numlua.show_config()
  local runtime = numlua.show_runtime()
  print = original
  assert_eq(config.numlua_version, numlua.VERSION)
  assert_true(type(config.lua_version) == "string")
  assert_true(type(runtime.memory_kb) == "number")
  assert_true(#printed >= 4)
  local path = numlua.get_include()
  assert_true(type(path) == "string" and #path > 0)
end)
