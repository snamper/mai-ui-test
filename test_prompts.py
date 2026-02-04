#!/usr/bin/env python3
"""测试各种提示词，找出能正确返回结果的"""
import requests
import json
import time

# 获取示例图片
sample_resp = requests.get("http://localhost:8080/api/sample/figure2")
image_b64 = sample_resp.json()["image_base64"]

# 测试的提示词列表
prompts = [
    # 中文 - 点击操作
    ("点击设置按钮", "点击"),
    ("点击搜索图标", "点击"),
    ("点击返回按钮", "点击"),
    ("点击邮件图标", "点击"),
    ("点击主页图标", "点击"),
    
    # 中文 - 单元素定位
    ("找到设置图标，返回 [x1,y1,x2,y2]", "单元素"),
    ("找到邮件图标，返回 [x1,y1,x2,y2]", "单元素"),
    ("找到搜索按钮，返回 [x1,y1,x2,y2]", "单元素"),
    ("定位底部导航栏中的主页按钮，返回边界框", "单元素"),
    ("找到右上角的更多按钮，返回 [x1,y1,x2,y2]", "单元素"),
    
    # 中文 - 区域检测
    ("定位底部导航栏的所有图标，返回坐标列表", "区域"),
    ("检测顶部工具栏的所有按钮，返回边界框", "区域"),
    ("找出所有可点击的图标，返回 [x1,y1,x2,y2]", "区域"),
    
    # 中文 - 多元素
    ("列出所有 UI 元素及其坐标 [x1,y1,x2,y2]", "多元素"),
    ("检测所有图标元素，返回边界框列表", "多元素"),
    
    # 中文 - 文本
    ("检测所有文本元素，返回边界框", "文本"),
    ("找到包含设置文字的元素，返回坐标", "文本"),
    
    # 英文 - 点击
    ("Click the settings button", "click"),
    ("Click the email icon", "click"),
    ("Click the search icon", "click"),
    ("Click the home button", "click"),
    
    # 英文 - 单元素
    ("Find the settings icon, return [x1,y1,x2,y2]", "single"),
    ("Locate the email icon, return bounding box", "single"),
    ("Find the search button, return [x1,y1,x2,y2]", "single"),
    
    # 英文 - 区域
    ("Return bounding boxes for ALL icons on the bottom navigation bar", "region"),
    ("Detect all buttons in the toolbar, return bboxes", "region"),
    
    # 英文 - 多元素
    ("List all UI elements with their [x1,y1,x2,y2] coordinates", "multi"),
    ("Detect all icon elements and return bounding boxes", "multi"),
]

results = {"success": [], "failed": []}

print("=" * 60)
print("开始测试提示词...")
print("=" * 60)

for prompt, category in prompts:
    try:
        start = time.time()
        resp = requests.post(
            "http://localhost:8080/api/detect",
            json={"prompt": prompt, "image_base64": image_b64},
            timeout=30
        )
        elapsed = time.time() - start
        data = resp.json()
        
        boxes = data.get("boxes", [])
        success = data.get("success", False) or len(boxes) > 0
        
        status = "✅" if success else "❌"
        print(f"{status} [{category}] {prompt[:40]}... ({elapsed:.2f}s) → {len(boxes)} boxes")
        
        if success:
            results["success"].append({
                "prompt": prompt,
                "category": category,
                "time": round(elapsed, 2),
                "boxes": len(boxes)
            })
        else:
            results["failed"].append({
                "prompt": prompt,
                "category": category,
                "raw": data.get("raw_response", "")[:100]
            })
            
    except Exception as e:
        print(f"❌ [{category}] {prompt[:40]}... → 错误: {e}")
        results["failed"].append({"prompt": prompt, "category": category, "error": str(e)})

print("\n" + "=" * 60)
print(f"成功: {len(results['success'])} / 失败: {len(results['failed'])}")
print("=" * 60)

print("\n✅ 成功的提示词:")
for item in results["success"]:
    print(f"  - [{item['category']}] {item['prompt']} ({item['time']}s, {item['boxes']} boxes)")

print("\n❌ 失败的提示词:")
for item in results["failed"]:
    print(f"  - [{item['category']}] {item['prompt']}")

# 保存结果
with open("/tmp/prompt_test_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("\n结果已保存到 /tmp/prompt_test_results.json")
