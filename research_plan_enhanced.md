# 基于论文2509.03531的Token级幻觉检测研究规划

**研究目标：** 实时token级幻觉检测与干预系统  
**项目周期：** 6个月  
**目标期刊：** EMNLP 2025  

---

## 🎯 研究目标与核心创新

### 主要创新点（相对论文2509.03531的改进）

| 维度 | 论文2509.03531 | 我们的改进 |
|------|----------------|-----------|
| **检测精度** | AUC 0.90, R@0.1=70% | 目标AUC>0.93, R@0.1>80% |
| **实时性** | 基础流式检测 | <20ms/token + 风险累积策略 |
| **干预机制** | 简单弃权 | 多级干预+Agent环境验证 |
| **检测范围** | 仅实体级 | 实体+关系+推理链全覆盖 |
| **跨域泛化** | 5个模型泛化 | 10+领域+中文支持 |
| **部署成本** | 高成本标注 | 半监督+主动学习降成本 |

### 核心研究目标

**主目标：** 设计并实现一个能在生成过程中实时检测幻觉的系统

**关键指标：**
- ✅ **粒度：** Token级（最细粒度）
- ✅ **延迟：** <20ms per token（实时）
- ✅ **准确率：** AUC > 0.93, R@0.1 > 80%（SOTA）
- ✅ **完整性：** 检测+干预一体化
- ✅ **泛化性：** 跨模型、跨领域、跨语言

---

## 📊 数据集规划（基于论文2509.03531经验）

### 1. 核心训练数据集

#### A. 基于论文LongFact++扩展 ⭐⭐⭐⭐⭐

**借鉴论文经验：**
- 使用论文的自动标注流水线（Claude 4 + 网络搜索）
- 扩展到中文和多领域场景
- 目标：5,000个高质量Token级标注样本

**扩展计划：**
```yaml
原论文: 22,000 prompts (英语)
我们的扩展: 
  - 中文: 10,000 prompts (中文法律、医疗、教育)
  - 英文: 15,000 prompts (保留并扩展原论文数据)
  - 多模态: 2,000 prompts (包含图表、代码)

标注质量目标:
  - 人工一致性: >90% (论文84%)
  - 召回率: >85% (论文80.6%)
  - 假阳性: <10% (论文15.8%)
```

#### B. TruthfulQA + Token级扩展 ⭐⭐⭐⭐⭐

**数据准备：**
```python
# 基于原论文的标注方法，扩展TruthfulQA
from datasets import load_dataset

# 加载TruthfulQA
truthfulqa = load_dataset("truthful_qa", "generation")
validation = truthfulqa['validation']  # 817个样本

# 使用论文的方法进行Token级标注
def token_level_annotation(sample):
    """
    基于论文2509.03531的标注方法
    """
    # 1. 模型生成回答
    response = generate_response(sample['question'])
    
    # 2. 使用Claude/类似模型标注
    entities = extract_and_verify_entities(response)
    
    # 3. 转换为token级标签
    token_labels = convert_to_token_labels(entities)
    
    return {
        'question': sample['question'],
        'response': response,
        'token_labels': token_labels,
        'entities': entities
    }

# 目标：标注所有817个TruthfulQA样本
```

### 2. 验证和测试数据集

#### A. 短文本QA数据集

| 数据集 | 用途 | 样本数 | 备注 |
|--------|------|--------|------|
| **TruthfulQA** | 主要验证 | 817 | Token级扩展 |
| **HaluEval** | 额外验证 | 500 | 多类型幻觉 |
| **FreshQA** | 时效性测试 | 600 | 最新信息幻觉 |

#### B. 长文本生成数据集

| 数据集 | 用途 | 样本数 | 备注 |
|--------|------|--------|------|
| **LongFact** | 主测试集 | 1,000 | 复现论文结果 |
| **LongFact++** | 扩展测试 | 1,000 | 论文原版 |
| **自建中文长文** | 中文验证 | 500 | 创新点 |

#### C. Agent任务数据集

| 数据集 | 用途 | 任务数 | 创新验证 |
|--------|------|--------|----------|
| **ToolBench** | 工具调用 | 100 | 实时干预 |
| **WebShop** | 购物Agent | 50 | 多步推理幻觉 |
| **自建Agent场景** | 真实应用 | 30 | 创新性验证 |

### 3. 数据标注策略（基于论文经验优化）

**借鉴论文流水线并改进：**

```yaml
步骤1: 模型生成
  - 使用GPT-4, Claude, Gemini等多种模型
  - 生成多样化幻觉内容
  - 目标：每个prompt生成5个回答

步骤2: 自动标注流水线
  - 基于论文方法，使用Claude 4 Sonnet + 搜索
  - 改进：多模型投票机制
  - 质量控制：交叉验证+一致性检查

步骤3: 人工验证
  - 招募3-5名标注员
  - 随机抽取20%样本人工验证
  - 目标：Kappa > 0.8 (论文未明确给出)

步骤4: 质量提升
  - 主动学习：标注不确定性高的样本
  - 错误分析：识别标注错误模式
  - 迭代改进：持续优化标注规则
```

---

## 🛠️ 技术架构设计

### 1. 检测器架构（基于论文探针改进）

#### A. 多层次特征提取

**借鉴论文但增强：**
```python
# 论文方法：简单线性探针
class PaperStyleProbe(nn.Module):
    def __init__(self, hidden_size):
        self.linear = nn.Linear(hidden_size, 1)
    
    def forward(self, hidden_states):
        return torch.sigmoid(self.linear(hidden_states))

# 我们的改进：多层次特征
class EnhancedDetector(nn.Module):
    def __init__(self, config):
        # 1. Token级特征（论文已有）
        self.token_probe = nn.Linear(config.hidden_size, 1)
        
        # 2. 上下文感知特征（新增）
        self.context_attention = nn.MultiheadAttention(
            embed_dim=config.hidden_size,
            num_heads=8
        )
        
        # 3. 实体级特征（论文重点，我们增强）
        self.entity_probe = nn.Linear(config.hidden_size, 1)
        
        # 4. 推理链特征（新增）
        self.reasoning_probe = nn.Linear(config.hidden_size, 1)
        
        # 5. 风险累积模块（创新）
        self.risk_accumulator = RiskAccumulator()
    
    def forward(self, hidden_states, attention_mask):
        # 多层次特征提取
        token_features = self.token_probe(hidden_states)
        context_features = self.extract_context_features(hidden_states)
        entity_features = self.entity_probe(hidden_states)
        reasoning_features = self.reasoning_probe(hidden_states)
        
        # 风险累积
        accumulated_risk = self.risk_accumulator(
            token_features, context_features, 
            entity_features, reasoning_features
        )
        
        return {
            'token_risk': token_features,
            'context_risk': context_features,
            'entity_risk': entity_features,
            'reasoning_risk': reasoning_features,
            'accumulated_risk': accumulated_risk
        }
```

#### B. 风险累积策略（核心创新）

**解决论文LoRA探针的延迟问题：**
```python
class RiskAccumulator(nn.Module):
    def __init__(self, window_size=10):
        self.window_size = window_size
        self.rnn = nn.LSTM(64, 32, batch_first=True)
        self.attention = nn.MultiheadAttention(32, 4)
    
    def forward(self, token_risks, context_risks, entity_risks, reasoning_risks):
        """
        累积风险计算，解决论文的即时性问题
        """
        # 1. 多层次风险融合
        combined_risks = torch.stack([
            token_risks.squeeze(-1),
            context_risks.squeeze(-1), 
            entity_risks.squeeze(-1),
            reasoning_risks.squeeze(-1)
        ], dim=-1)  # [batch, seq_len, 4]
        
        # 2. 时间序列建模
        lstm_out, _ = self.rnn(combined_risks)
        
        # 3. 注意力机制聚焦关键位置
        attended_out, attention_weights = self.attention(
            lstm_out, lstm_out, lstm_out
        )
        
        # 4. 风险预测
        final_risk = torch.sigmoid(self.predictor(attended_out))
        
        return final_risk, attention_weights

class StreamingDetector:
    """实时检测器，解决论文的实时性问题"""
    
    def __init__(self, model, detector_module, threshold=0.5):
        self.model = model
        self.detector = detector_module
        self.threshold = threshold
        self.risk_buffer = []
        
    def generate_with_detection(self, prompt, max_length=100):
        """生成并实时检测幻觉"""
        generated_tokens = []
        detection_results = []
        
        inputs = self.tokenizer(prompt, return_tensors='pt')
        
        for i in range(max_length):
            # 生成下一个token
            with torch.no_grad():
                outputs = self.model(**inputs)
                next_token_logits = outputs.logits[:, -1, :]
                next_token = torch.argmax(next_token_logits, dim=-1)
            
            # 实时检测
            hidden_states = outputs.hidden_states[-1]  # 最后一层
            detection_result = self.detector(
                hidden_states[:, -1:, :],  # 当前token
                attention_mask=None
            )
            
            current_risk = detection_result['accumulated_risk'].item()
            self.risk_buffer.append(current_risk)
            
            # 多级干预策略
            if current_risk > self.threshold:
                intervention_level = self.determine_intervention(current_risk)
                
                if intervention_level == 'WARNING':
                    # 1级：警告但继续
                    detection_results.append({
                        'token': next_token.item(),
                        'risk': current_risk,
                        'intervention': 'warning'
                    })
                elif intervention_level == 'REGENERATE':
                    # 2级：重新生成
                    next_token = self.sample_alternative(
                        next_token_logits, temperature=0.8
                    )
                    detection_results.append({
                        'token': next_token.item(),
                        'risk': current_risk,
                        'intervention': 'regenerated'
                    })
                elif intervention_level == 'ABSTAIN':
                    # 3级：放弃回答
                    return {
                        'text': self.tokenizer.decode(generated_tokens),
                        'detection': detection_results,
                        'final_decision': 'abstained',
                        'reason': 'high_hallucination_risk'
                    }
            
            # 更新输入
            inputs['input_ids'] = torch.cat([
                inputs['input_ids'], 
                next_token.unsqueeze(0)
            ], dim=1)
            
            generated_tokens.append(next_token.item())
            
            # 检查结束
            if next_token.item() == self.tokenizer.eos_token_id:
                break
        
        return {
            'text': self.tokenizer.decode(generated_tokens),
            'detection': detection_results,
            'final_decision': 'completed',
            'avg_risk': np.mean(self.risk_buffer)
        }
```

### 2. 干预机制设计（基于论文选择性回答改进）

**论文只有简单的选择性回答，我们设计多级干预：**

```python
class MultiLevelIntervention:
    """多级干预机制"""
    
    def __init__(self, thresholds):
        self.thresholds = thresholds  # [0.3, 0.6, 0.8]
    
    def determine_intervention(self, current_risk, risk_history):
        """根据当前风险和历史决定干预级别"""
        
        if current_risk > self.thresholds[2]:  # >0.8
            return 'ABSTAIN'  # 放弃回答
        
        elif current_risk > self.thresholds[1]:  # >0.6
            # 检查风险趋势
            recent_trend = np.mean(risk_history[-5:]) - np.mean(risk_history[-10:-5])
            if recent_trend > 0.1:  # 风险上升
                return 'REGENERATE'  # 重新生成
            else:
                return 'WARNING'  # 警告但继续
        
        elif current_risk > self.thresholds[0]:  # >0.3
            return 'WARNING'  # 警告但继续
        
        else:
            return 'NONE'  # 无干预
    
    def execute_intervention(self, intervention_type, context):
        """执行具体的干预措施"""
        
        if intervention_type == 'WARNING':
            return {
                'action': 'continue_with_caution',
                'message': 'Answer generated with uncertainty',
                'confidence_note': 'Please verify key facts'
            }
        
        elif intervention_type == 'REGENERATE':
            return {
                'action': 'regenerate',
                'method': 'increase_temperature',
                'new_temperature': min(context['temperature'] + 0.3, 1.0),
                'message': 'Regenerating with higher creativity'
            }
        
        elif intervention_type == 'ABSTAIN':
            return {
                'action': 'abstain',
                'message': 'I cannot provide a reliable answer to this question.',
                'suggestion': 'Please rephrase or provide more context.',
                'fallback': 'I am unsure about the accuracy of my knowledge on this topic.'
            }

class AgentIntegration:
    """Agent环境集成"""
    
    def __init__(self, detector, intervention_system):
        self.detector = detector
        self.intervention = intervention_system
        
    def agent_step_with_detection(self, agent_state, action):
        """Agent步骤中的实时幻觉检测"""
        
        # 执行动作
        result = agent_state.execute_action(action)
        
        # 如果产生文本，进行幻觉检测
        if hasattr(result, 'text') and result.text:
            detection = self.detector.generate_with_detection(result.text)
            
            # 根据检测结果决定下一步
            if detection['final_decision'] == 'abstained':
                # Agent决定不执行当前计划
                return {
                    'agent_action': 'replan',  # 重新规划
                    'reason': 'hallucination_risk_detected',
                    'detection_info': detection,
                    'suggested_alternative': self.suggest_alternative(agent_state)
                }
            
            elif detection['avg_risk'] > 0.6:
                # 高风险，需要人工确认
                return {
                    'agent_action': 'request_confirmation',
                    'reason': 'medium_hallucination_risk',
                    'detection_info': detection,
                    'human_check_needed': True
                }
        
        return {
            'agent_action': 'continue',
            'result': result,
            'detection_info': detection if 'detection' in locals() else None
        }
```

### 3. 训练策略（基于论文经验优化）

**借鉴论文的LoRA方法并改进：**

```python
class EnhancedTrainingStrategy:
    """基于论文2509.03531的训练策略改进"""
    
    def __init__(self, model_config):
        # 1. 多任务学习（论文只有分类任务）
        self.tasks = {
            'token_classification': TokenClassificationTask(),
            'entity_detection': EntityDetectionTask(),
            'reasoning_verification': ReasoningTask(),
            'risk_prediction': RiskPredictionTask()
        }
        
        # 2. 课程学习（论文没有）
        self.curriculum = CurriculumLearning([
            'simple_factual',      # 简单事实问题
            'complex_entities',    # 复杂实体关系
            'reasoning_chains',    # 推理链验证
            'agent_scenarios'      # Agent场景
        ])
        
        # 3. 对比学习（新增）
        self.contrastive_loss = ContrastiveLoss(
            positive_margin=0.1,
            negative_margin=0.5
        )
        
        # 4. 知识蒸馏（论文没有）
        self.teacher_model = load_teacher_model()  # GPT-4等大模型
        
    def train_step(self, batch):
        """多任务训练步骤"""
        
        # 1. 前向传播
        student_outputs = self.student_model(batch['input_ids'])
        
        # 2. 多任务损失计算
        total_loss = 0
        task_losses = {}
        
        for task_name, task in self.tasks.items():
            task_output = getattr(student_outputs, task_name)
            task_loss = task.compute_loss(task_output, batch[f'{task_name}_labels'])
            total_loss += task_loss
            task_losses[task_name] = task_loss.item()
        
        # 3. 对比学习损失
        contrastive_loss = self.contrastive_loss(
            student_outputs.representations,
            batch['positive_pairs'],
            batch['negative_pairs']
        )
        total_loss += 0.1 * contrastive_loss
        
        # 4. 知识蒸馏损失（论文没有）
        with torch.no_grad():
            teacher_outputs = self.teacher_model(batch['input_ids'])
        
        distill_loss = self.compute_distillation_loss(
            student_outputs.representations,
            teacher_outputs.representations
        )
        total_loss += 0.05 * distill_loss
        
        # 5. 反向传播
        total_loss.backward()
        
        return {
            'total_loss': total_loss.item(),
            'task_losses': task_losses,
            'contrastive_loss': contrastive_loss.item(),
            'distill_loss': distill_loss.item()
        }

class CurriculumLearning:
    """课程学习策略"""
    
    def __init__(self, stages):
        self.stages = stages
        self.current_stage = 0
        self.stage_weights = {
            'simple_factual': 1.0,
            'complex_entities': 0.8,
            'reasoning_chains': 0.6,
            'agent_scenarios': 0.4
        }
    
    def get_training_samples(self, dataset, batch_size):
        """根据当前阶段选择训练样本"""
        
        current_stage = self.stages[self.current_stage]
        stage_weight = self.stage_weights[current_stage]
        
        # 筛选适合当前阶段的样本
        stage_samples = self.filter
